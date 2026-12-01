#include "dgl/ops/ffmpeg.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <charconv>
#include <cstring>
#include <random>
#include <string_view>
#include <thread>

#include "core/file_access.h"
#include "dgl/ops/ffmpeg_process.h"
#include "httplib.h"

namespace sd::dgl::ops {
    class MediaSocket {
        socket_t socket_;

    public:
        explicit MediaSocket(socket_t sock)
            : socket_(sock) {}
        MediaSocket(const MediaSocket&)            = delete;
        MediaSocket& operator=(const MediaSocket&) = delete;
        ~MediaSocket() {
            if (socket_ != INVALID_SOCKET)
                httplib::detail::close_socket(socket_);
        }
        socket_t get() const { return socket_; }
    };

    class SeekableMediaInput {
        MediaInput& input_;
        MediaSocket server_;
        std::atomic<bool> stopping_{false};
        std::thread listener_;
        std::string route_;
        std::string url_;

        static void close_on_exec(socket_t socket) noexcept {
#ifndef _WIN32
            if (socket != INVALID_SOCKET)
                fcntl(socket, F_SETFD, FD_CLOEXEC);
#endif
        }

        static socket_t create_socket() {
#ifdef _WIN32
            return WSASocketW(AF_INET, SOCK_STREAM, IPPROTO_TCP, nullptr, 0, WSA_FLAG_NO_HANDLE_INHERIT);
#elif defined(__linux__)
            return ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, IPPROTO_TCP);
#else
            const auto socket = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
            close_on_exec(socket);
            return socket;
#endif
        }

        bool send_all(socket_t socket, std::string_view bytes) const {
#ifdef MSG_NOSIGNAL
            constexpr int flags = MSG_NOSIGNAL;
#else
            constexpr int flags = 0;
#endif
            while (!bytes.empty() && !stopping_) {
                const auto count = httplib::detail::send_socket(socket, bytes.data(), bytes.size(), flags);
                if (count <= 0)
                    return false;
                bytes.remove_prefix(size_t(count));
            }
            return bytes.empty();
        }

        static bool number(std::string_view text, uint64_t& result) {
            if (text.empty())
                return false;
            const auto end    = text.data() + text.size();
            const auto parsed = std::from_chars(text.data(), end, result);
            return parsed.ec == std::errc{} && parsed.ptr == end;
        }

        void serve(socket_t socket) {
            if (!httplib::detail::set_socket_opt_time(socket, SOL_SOCKET, SO_RCVTIMEO, 2, 0) ||
                !httplib::detail::set_socket_opt_time(socket, SOL_SOCKET, SO_SNDTIMEO, 2, 0))
                return;
#ifdef SO_NOSIGPIPE
            if (!httplib::detail::set_socket_opt(socket, SOL_SOCKET, SO_NOSIGPIPE, 1))
                return;
#endif
            std::array<char, 8192> request;
            size_t size = 0;
            std::string_view headers;
            while (size < request.size() && !stopping_) {
                const auto count = httplib::detail::read_socket(socket, request.data() + size, request.size() - size, 0);
                if (count <= 0)
                    return;
                size += size_t(count);
                const auto text = std::string_view(request.data(), size);
                const auto end  = text.find("\r\n\r\n");
                if (end != std::string_view::npos) {
                    headers = text.substr(0, end + 2);
                    break;
                }
            }
            const auto newline = headers.find("\r\n");
            if (newline == std::string_view::npos)
                return;
            const auto line   = headers.substr(0, newline);
            const bool head   = line.substr(0, 5) == "HEAD ";
            const auto prefix = (head ? "HEAD " : "GET ") + route_ + " HTTP/1.";
            if (line != prefix + "1" && line != prefix + "0") {
                send_all(socket, "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                return;
            }
            headers.remove_prefix(newline + 2);
            const auto total = input_.size();
            uint64_t first = 0, end = total;
            bool partial = false;
            while (!headers.empty()) {
                const auto next = headers.find("\r\n");
                if (next == std::string_view::npos)
                    return;
                const auto header = headers.substr(0, next);
                headers.remove_prefix(next + 2);
                const auto colon = header.find(':');
                if (colon != 5 || !std::equal(header.begin(), header.begin() + 5, "range",
                                              [](unsigned char a, char b) { return std::tolower(a) == b; }))
                    continue;
                auto range       = header.substr(colon + 1);
                const auto start = range.find_first_not_of(" \t");
                if (start != std::string_view::npos)
                    range.remove_prefix(start);
                if (range.substr(0, 6) != "bytes=")
                    return;
                range.remove_prefix(6);
                const auto dash = range.find('-');
                uint64_t last   = 0;
                if (partial || dash == std::string_view::npos || !number(range.substr(0, dash), first) || first >= total ||
                    (dash + 1 < range.size() && (!number(range.substr(dash + 1), last) || last < first))) {
                    send_all(socket, "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */" +
                                         std::to_string(total) + "\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                    return;
                }
                if (dash + 1 < range.size() && last < total)
                    end = last + 1;
                partial = true;
            }

            auto response = std::string(partial ? "HTTP/1.1 206 Partial Content\r\n" : "HTTP/1.1 200 OK\r\n");
            response += "Connection: close\r\nAccept-Ranges: bytes\r\nContent-Type: application/octet-stream\r\nContent-Length: " +
                        std::to_string(end - first) + "\r\n";
            if (partial)
                response += "Content-Range: bytes " + std::to_string(first) + "-" + std::to_string(end - 1) + "/" + std::to_string(total) + "\r\n";
            if (!send_all(socket, response + "\r\n") || head)
                return;
            std::array<char, 65536> buffer;
            while (first < end && !stopping_) {
                const auto count = size_t(std::min<uint64_t>(end - first, buffer.size()));
                input_.read(first, buffer.data(), count);
                if (!send_all(socket, std::string_view(buffer.data(), count)))
                    return;
                first += count;
            }
        }

        void listen() noexcept {
            while (!stopping_) {
                const auto ready = httplib::detail::select_read(server_.get(), 0, 50000);
                if (ready < 0)
                    return;
                if (!ready || stopping_)
                    continue;
#ifdef __linux__
                const MediaSocket client(::accept4(server_.get(), nullptr, nullptr, SOCK_CLOEXEC));
#else
                const MediaSocket client(::accept(server_.get(), nullptr, nullptr));
                close_on_exec(client.get());
#endif
                if (client.get() != INVALID_SOCKET) {
                    try {
                        serve(client.get());
                    } catch (const std::exception&) {
                        // End this request if the input or response could not be read.
                    }
                }
            }
        }

    public:
        explicit SeekableMediaInput(MediaInput& input)
            : input_(input), server_(create_socket()) {
            if (server_.get() == INVALID_SOCKET)
                throw std::runtime_error("cannot create a seekable input socket for FFmpeg");
            std::random_device random;
            route_ = "/media";
            for (int i = 0; i < 8; ++i)
                route_ += '-' + std::to_string(random());
            sockaddr_in address{};
            address.sin_family      = AF_INET;
            address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            if (::bind(server_.get(), reinterpret_cast<const sockaddr*>(&address), sizeof(address)) ||
                ::listen(server_.get(), 2))
                throw std::runtime_error("cannot bind a seekable input for FFmpeg");
            socklen_t length = sizeof(address);
            if (::getsockname(server_.get(), reinterpret_cast<sockaddr*>(&address), &length))
                throw std::runtime_error("cannot get the seekable FFmpeg input port");
            url_      = "http://127.0.0.1:" + std::to_string(ntohs(address.sin_port)) + route_;
            listener_ = std::thread([this] { listen(); });
        }

        ~SeekableMediaInput() {
            stopping_ = true;
            listener_.join();
        }

        const std::string& url() const { return url_; }
    };

    static uint64_t box_size(const uint8_t* data, size_t size) {
        uint64_t value = 0;
        for (size_t i = 0; i < size; ++i)
            value = (value << 8) | data[i];
        return value;
    }

    static bool is_mov(MediaInput& input) {
        for (uint64_t offset = 0, boxes = 0; boxes < 128 && input.size() - offset >= 8; ++boxes) {
            uint8_t header[8];
            input.read(offset, header, sizeof(header));
            const auto* type     = header + 4;
            auto size            = box_size(header, 4);
            uint64_t header_size = 8;
            if (size == 1) {
                if (input.size() - offset < 16)
                    return false;
                uint8_t extended[8];
                input.read(offset + 8, extended, sizeof(extended));
                size        = box_size(extended, sizeof(extended));
                header_size = 16;
            } else if (!size) {
                size = input.size() - offset;
            }
            if (size < header_size || size > input.size() - offset)
                return false;
            if (!std::memcmp(type, "ftyp", 4) || !std::memcmp(type, "moov", 4))
                return true;
            offset += size;
        }
        return false;
    }

    using FFmpegArgs = std::vector<std::filesystem::path>;

    static FFmpegArgs ffmpeg_args() {
        return {"-hide_banner", "-nostdin", "-loglevel", "error", "-xerror"};
    }

    static FFmpegOutput convert_input(MediaInput& input, const FFmpegArgs& output_args, size_t limit) {
        if (!ffmpeg_available(true))
            return {};
        auto args = ffmpeg_args();
        args.insert(args.end(), {"-format_whitelist", "aac,aiff,avi,flac,matroska,webm,mov,mp4,m4a,3gp,3g2,mj2,mp3,mpeg,mpegts,ogg,wav,webp,webp_pipe"});
        std::unique_ptr<SeekableMediaInput> seekable;
        std::vector<uint8_t> file_bytes;
        const std::vector<uint8_t>* bytes = nullptr;
        if (!input.path().empty() && !active_file_access.callback) {
            args.insert(args.end(), {"-protocol_whitelist", "file", "-i", std::filesystem::absolute(input.path())});
        } else {
            if (is_mov(input)) {
                seekable = std::make_unique<SeekableMediaInput>(input);
                args.insert(args.end(), {"-protocol_whitelist", "http,tcp", "-f", "mov", "-enable_drefs", "0", "-http_proxy", "", "-i", seekable->url()});
            } else {
                bytes = input.bytes();
                if (!bytes) {
                    if (input.size() > media_decode_limit)
                        throw std::runtime_error("FFmpeg input exceeds 256 MiB");
                    file_bytes = input.read(0, size_t(input.size()));
                    bytes      = &file_bytes;
                }
                args.insert(args.end(), {"-protocol_whitelist", "pipe", "-i", "pipe:0"});
            }
        }
        args.insert(args.end(), output_args.begin(), output_args.end());
        const std::vector<uint8_t> empty;
        return run_ffmpeg(args, bytes ? *bytes : empty, limit);
    }

    AudioReadResult decode_audio(MediaInput& input) {
        try {
            return decode_wav(input);
        } catch (const UnsupportedMedia&) {
            const auto converted = convert_input(input, {"-map", "0:a:0", "-c:a", "pcm_f32le", "-f", "wav", "pipe:1"}, media_decode_limit + wav_container_overhead);
            if (!converted.available)
                throw;
            MediaInput wav(converted.bytes);
            return decode_wav(wav, true);
        }
    }

    VideoReadResult decode_video_with_fallback(MediaInput& input, size_t max_frames, int64_t fps_num, int64_t fps_den, bool include_audio) {
        try {
            return decode_video(input, max_frames, fps_num, fps_den, include_audio);
        } catch (const UnsupportedMedia&) {
            FFmpegArgs output = {"-map", "0:V:0", "-c:v", "rawvideo", "-pix_fmt", "bgr24"};
            if (include_audio) {
                output.insert(output.end(), {"-map", "0:a:0?", "-c:a", "pcm_f32le", "-af", "aresample=async=1:first_pts=0"});
            } else {
                output.emplace_back("-an");
            }
            if (fps_num) {
                const auto filter = "fps=" + std::to_string(fps_num) + "/" + std::to_string(fps_den) + ":round=up:start_time=0";
                output.insert(output.end(), {"-vf", filter});
            }
            output.insert(output.end(), {"-vsync", "1"});
            if (max_frames)
                output.insert(output.end(), {"-frames:v", std::to_string(max_frames)});
            output.insert(output.end(), {"-f", "avi", "pipe:1"});
            const auto converted = convert_input(input, output, media_decode_limit * 2);
            if (!converted.available)
                throw;
            MediaInput avi(converted.bytes);
            return decode_avi(avi, max_frames, fps_num, fps_den, include_audio, true);
        }
    }

    std::vector<uint8_t> encode_audio(const AudioReadResult& audio, const std::string& format, bool pcm16) {
        if (format == "wav")
            return encode_wav(*audio.samples, audio.sample_rate, pcm16);
        auto args       = ffmpeg_args();
        const auto view = audio_view(*audio.samples, audio.sample_rate);
        args.insert(args.end(), {"-f", "f32le", "-ar", std::to_string(view.sample_rate), "-ac", std::to_string(view.channels),
                                 "-i", "pipe:0", "-map", "0:a:0"});
        if (format == "flac") {
            args.insert(args.end(), {"-c:a", "flac", "-f", "flac"});
        } else if (format == "mp3") {
            args.insert(args.end(), {"-c:a", "libmp3lame", "-f", "mp3"});
        } else if (format == "m4a") {
            args.insert(args.end(), {"-c:a", "aac", "-movflags", "+empty_moov+default_base_moof", "-f", "mp4"});
        } else {
            throw UnsupportedMedia("unsupported audio output format '" + format + "'");
        }
        if (!ffmpeg_available(true))
            throw UnsupportedMedia("audio output supports .wav only without FFmpeg");
        args.emplace_back("pipe:1");
        auto converted = run_ffmpeg(args, encode_pcm_audio(view, false, 0, view.sample_count), media_decode_limit);
        if (!converted.available)
            throw UnsupportedMedia("audio output supports .wav only without FFmpeg");
        return std::move(converted.bytes);
    }

    std::vector<uint8_t> encode_video_with_ffmpeg(const sd_tensor_t& frames, const VideoSaveOptions& options, const std::string& format, const std::filesystem::path* path) {
        const bool audio = options.audio.samples && options.audio.samples->bytes;
        auto args        = ffmpeg_args();
        args.insert(args.end(), {"-f", "avi", "-i", "pipe:0", "-map", "0:v:0"});
        if (audio)
            args.insert(args.end(), {"-map", "0:a:0?"});
        const auto crf = std::to_string(40 - options.quality * 22 / 100);
        if (format == "mp4") {
            args.insert(args.end(), {"-c:v", "libx264", "-crf", crf, "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p"});
            if (audio)
                args.insert(args.end(), {"-c:a", "aac"});
            args.insert(args.end(), {"-movflags", path ? "+faststart" : "+frag_keyframe+empty_moov+default_base_moof"});
        } else if (format == "webm") {
            args.insert(args.end(), {"-c:v", "libvpx-vp9", "-crf", crf, "-b:v", "0", "-pix_fmt", "yuv420p"});
            if (audio)
                args.insert(args.end(), {"-c:a", "libopus"});
        } else {
            throw UnsupportedMedia("unsupported video output format '" + format + "'");
        }
        if (!ffmpeg_available(true))
            throw UnsupportedMedia("video output format '" + format + "' requires FFmpeg");
        args.insert(args.end(), {"-f", format});
        if (path)
            args.insert(args.end(), {"-y", std::filesystem::absolute(*path)});
        else
            args.emplace_back("pipe:1");
        auto raw_options  = options;
        raw_options.jpeg  = false;
        raw_options.pcm16 = false;
        auto converted    = run_ffmpeg(args, encode_avi(frames, raw_options), media_decode_limit);
        if (!converted.available)
            throw UnsupportedMedia("video output format '" + format + "' requires FFmpeg");
        return std::move(converted.bytes);
    }
}
