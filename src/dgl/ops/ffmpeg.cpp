#include "dgl/ops/ffmpeg.h"

#include <array>
#include <cstring>
#include <random>
#include <thread>

#include "core/file_access.h"
#include "dgl/ops/ffmpeg_process.h"
#include "httplib.h"

namespace sd::dgl::ops {
    class SeekableMediaInput {
        httplib::Server server_;
        std::thread listener_;
        std::string url_;

    public:
        explicit SeekableMediaInput(MediaInput& input) {
            std::random_device random;
            std::string route = "/media";
            for (int i = 0; i < 8; ++i)
                route += '-' + std::to_string(random());
            server_.new_task_queue = [] { return new httplib::ThreadPool(1, 2); };
            server_.set_read_timeout(2);
            server_.set_write_timeout(2);
            server_.set_keep_alive_max_count(1);
            server_.Get(route, [&input](const httplib::Request&, httplib::Response& response) {
                response.set_header("Accept-Ranges", "bytes");
                response.set_content_provider(size_t(input.size()), "application/octet-stream",
                                              [&input](size_t offset, size_t length, httplib::DataSink& sink) {
                                                  std::array<char, 65536> buffer;
                                                  const auto count = std::min(length, buffer.size());
                                                  try {
                                                      input.read(offset, buffer.data(), count);
                                                  } catch (const std::exception&) {
                                                      return false;
                                                  }
                                                  return sink.write(buffer.data(), count);
                                              });
            });
            const int port = server_.bind_to_any_port("127.0.0.1");
            if (port < 0)
                throw std::runtime_error("cannot bind a seekable input for FFmpeg");
            url_      = "http://127.0.0.1:" + std::to_string(port) + route;
            listener_ = std::thread([this] {
                if (!server_.listen_after_bind())
                    server_.decommission();
            });
            server_.wait_until_ready();
            if (!server_.is_running()) {
                listener_.join();
                throw std::runtime_error("cannot start a seekable input for FFmpeg");
            }
        }

        ~SeekableMediaInput() {
            server_.stop();
            listener_.join();
        }

        const std::string& url() const { return url_; }
    };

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
            uint8_t header[8]{};
            input.read(0, header, size_t(std::min<uint64_t>(sizeof(header), input.size())));
            const bool mov = !std::memcmp(header + 4, "ftyp", 4) || !std::memcmp(header + 4, "moov", 4) ||
                             !std::memcmp(header + 4, "mdat", 4) || !std::memcmp(header + 4, "wide", 4);
            if (mov && input.size() <= SIZE_MAX) {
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
            const auto converted = convert_input(input, {"-map", "0:a:0", "-c:a", "pcm_f32le", "-f", "wav", "pipe:1"}, media_decode_limit);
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
            output.insert(output.end(), {"-fps_mode", "cfr"});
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
