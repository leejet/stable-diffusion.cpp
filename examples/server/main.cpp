#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <signal.h>
#include <unistd.h>
#endif

// cpp-httplib must include Winsock2 before other headers include windows.h.
#include "server_access.h"

#include "async_jobs.h"
#include "common/common.h"
#include "common/resource_owners.hpp"
#include "model_catalog.h"
#include "routes.h"
#include "runtime.h"

#ifdef HAVE_INDEX_HTML
#include "frontend/dist/gen_index_html.h"
#endif

static bool is_unix_socket_path(const std::string& address) {
    const std::string suffix = ".sock";
    return address.size() >= suffix.size() &&
           address.compare(address.size() - suffix.size(), suffix.size(), suffix) == 0;
}

// cpp-httplib treats a leading '@' as a Linux abstract socket; keep it a filesystem path.
static std::string unix_socket_bind_path(const std::string& address) {
    return address[0] == '@' ? "./" + address : address;
}

static std::filesystem::path bound_unix_socket_path;

static void remove_bound_unix_socket() {
#ifdef _WIN32
    DeleteFileW(bound_unix_socket_path.c_str());
#else
    unlink(bound_unix_socket_path.c_str());
#endif
}

#ifdef _WIN32
static BOOL WINAPI remove_unix_socket_on_console_exit(DWORD event) {
    // Logoff and shutdown events do not stop a console program running as a service.
    if (event == CTRL_C_EVENT || event == CTRL_BREAK_EVENT || event == CTRL_CLOSE_EVENT) {
        remove_bound_unix_socket();
    }
    // Return FALSE so the default handler still terminates the process.
    return FALSE;
}
#else
static const int unix_socket_cleanup_signals[] = {SIGINT, SIGTERM, SIGHUP};
static struct sigaction previous_signal_actions[std::size(unix_socket_cleanup_signals)];

static void remove_unix_socket_on_signal(int sig) {
    remove_bound_unix_socket();
    raise(sig);
    // The default action is dropped for PID 1 in a container, so exit here.
    _exit(128 + sig);
}
#endif

static void install_unix_socket_cleanup(const std::string& path) {
    bound_unix_socket_path = std::filesystem::u8path(path);
#ifdef _WIN32
    SetConsoleCtrlHandler(remove_unix_socket_on_console_exit, TRUE);
#else
    struct sigaction action = {};
    action.sa_handler       = remove_unix_socket_on_signal;
    // Restore the default action and keep the signal unblocked, so raise() acts at once.
    action.sa_flags = SA_RESETHAND | SA_NODEFER;
    sigemptyset(&action.sa_mask);
    for (size_t i = 0; i < std::size(unix_socket_cleanup_signals); i++) {
        sigaction(unix_socket_cleanup_signals[i], nullptr, &previous_signal_actions[i]);
        // Keep signals the parent ignores, such as SIGINT for background jobs or SIGHUP under nohup.
        if (previous_signal_actions[i].sa_handler != SIG_IGN) {
            sigaction(unix_socket_cleanup_signals[i], &action, nullptr);
        }
    }
#endif
}

static void uninstall_unix_socket_cleanup() {
#ifdef _WIN32
    SetConsoleCtrlHandler(remove_unix_socket_on_console_exit, FALSE);
#else
    for (size_t i = 0; i < std::size(unix_socket_cleanup_signals); i++) {
        sigaction(unix_socket_cleanup_signals[i], &previous_signal_actions[i], nullptr);
    }
#endif
}

static void print_usage(const char* argv0, const std::vector<ArgOptions>& options_list) {
    std::cout << version_string() << "\n";
    std::cout << "Usage: " << argv0 << " [options]\n\n";
    std::cout << "Svr Options:\n";
    options_list[0].print();
    std::cout << "\nContext Options:\n";
    options_list[1].print();
    std::cout << "\nDefault Generation Options:\n";
    options_list[2].print();
}

static void parse_args(int argc,
                       const char** argv,
                       SDSvrParams& svr_params,
                       SDContextParams& ctx_params,
                       SDGenerationParams& default_gen_params) {
    std::vector<ArgOptions> options_vec = {
        svr_params.get_options(),
        ctx_params.get_options(),
        default_gen_params.get_options(),
    };
    svr_params.add_access_options(options_vec[0], options_vec);

    if (!parse_options(argc, argv, options_vec)) {
        print_usage(argv[0], options_vec);
        exit(svr_params.normal_exit ? 0 : 1);
    }

    log_level = svr_params.log_level;
    log_color = svr_params.color;

    if (ctx_params.list_devices) {
        exit(ctx_params.print_devices() ? 0 : 1);
    }

    if (!svr_params.resolve_and_validate() ||
        !ctx_params.resolve_and_validate(ctx_params.model_path.empty() && ctx_params.diffusion_model_path.empty() ? METADATA : IMG_GEN) ||
        !default_gen_params.resolve_and_validate(IMG_GEN,
                                                 ctx_params.lora_model_dir,
                                                 ctx_params.hires_upscalers_dir)) {
        print_usage(argv[0], options_vec);
        exit(1);
    }
}

void sd_log_cb(enum sd_log_level_t level, const char* log, void* data) {
    SDSvrParams* svr_params = (SDSvrParams*)data;
    log_print(level, log, svr_params->log_level, svr_params->color);
}

int main(int argc, const char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--version") {
        std::cout << version_string() << "\n";
        return EXIT_SUCCESS;
    }
    SDSvrParams svr_params;
    SDContextParams ctx_params;
    // Preserve the CLI default while disabling cwd scans for sd-server.
    ctx_params.lora_model_dir.clear();
    SDGenerationParams default_gen_params;

    parse_args(argc, argv, svr_params, ctx_params, default_gen_params);
    const LogCallbackRegistration log_callback(sd_log_cb, &svr_params);

    LOG_VERBOSE("version: %s", version_string().c_str());
    LOG_VERBOSE("%s", sd_get_system_info());
    LOG_DEBUG("%s", svr_params.to_string().c_str());
    LOG_DEBUG("%s", ctx_params.to_string().c_str());
    LOG_DEBUG("%s", default_gen_params.to_string().c_str());

    if (!ctx_params.register_rpc_devices()) {
        return 1;
    }
    ctx_params.rpc_servers.reset();

    SDOptPtr sd_ctx_params = ctx_params.to_context_opt();
    ServerModels models;
    models.context.reset(create_sd_context(sd_ctx_params));
    if (!models.context) {
        LOG_ERROR("sd_ctx_create failed: %s", sd_get_last_error());
        return 1;
    }
    try {
        configure_server_file_access(models, svr_params, ctx_params);
    } catch (const std::exception& error) {
        LOG_ERROR("Context setup failed: %s", error.what());
        return 1;
    }

    std::mutex sd_ctx_mutex;

    std::vector<LoraEntry> lora_cache;
    std::mutex lora_mutex;
    std::vector<UpscalerEntry> upscaler_cache;
    std::mutex upscaler_mutex;
    AsyncJobManager async_job_manager;
    async_job_manager.max_pending_jobs =
        static_cast<size_t>(svr_params.max_pending_jobs);
    async_job_manager.completed_ttl_seconds =
        static_cast<int64_t>(svr_params.completed_ttl_seconds);
    ServerRuntime runtime = {
        models.context.get(),
        &sd_ctx_mutex,
        &svr_params,
        &ctx_params,
        &default_gen_params,
        &lora_cache,
        &lora_mutex,
        &upscaler_cache,
        &upscaler_mutex,
        &async_job_manager,
        &models,
    };

    try {
        initialize_server_models(runtime);
    } catch (const std::exception& e) {
        LOG_ERROR("model catalog initialization failed: %s", e.what());
        return 1;
    }

    std::thread async_worker(async_job_worker, std::ref(runtime));

    SDHttpServer svr(svr_params);

    std::string index_html;
#ifdef HAVE_INDEX_HTML
    index_html.assign(reinterpret_cast<const char*>(index_html_bytes), index_html_size);
#else
    index_html = "Stable Diffusion Server is running";
#endif
    register_index_endpoints(svr, svr_params, index_html);
    register_media_view_endpoint(svr, svr_params.media_view, models.file_access.output);
    register_openai_api_endpoints(svr, runtime);
    register_sdapi_endpoints(svr, runtime);
    register_sdcpp_api_endpoints(svr, runtime);
    register_dgl_endpoints(svr, runtime);
    register_model_endpoints(svr, runtime);

    const bool unix_socket      = is_unix_socket_path(svr_params.listen_ip);
    const std::string bind_host = unix_socket ? unix_socket_bind_path(svr_params.listen_ip) : svr_params.listen_ip;
    if (unix_socket) {
        svr.set_address_family(AF_UNIX);
    }
    const std::string listen_address =
        unix_socket ? "unix:" + bind_host
                    : "http://" + bind_host + ":" + std::to_string(svr_params.listen_port);

    // cpp-httplib ignores the port for AF_UNIX, but port 0 makes it query the
    // bound IP port and fail.
    const int bind_port = unix_socket ? 1 : svr_params.listen_port;

    int exit_code = 0;
    if (svr.bind_to_port(bind_host, bind_port)) {
        // Only clean up a socket this instance created; an occupied path fails to bind above.
        if (unix_socket) {
            install_unix_socket_cleanup(bind_host);
        }
        LOG_INFO("listening on: %s\n", listen_address.c_str());
        svr.listen_after_bind();
        if (unix_socket) {
            uninstall_unix_socket_cleanup();
            remove_bound_unix_socket();
        }
    } else {
        LOG_ERROR("failed to listen on: %s", listen_address.c_str());
        exit_code = 1;
    }

    {
        std::lock_guard<std::mutex> lock(async_job_manager.mutex);
        async_job_manager.stop = true;
    }
    async_job_manager.cv.notify_all();
    async_worker.join();
    return exit_code;
}
