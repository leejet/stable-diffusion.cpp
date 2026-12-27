#include "dgl/bindings/faces.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "dgl/bindings/conversion.h"
#include "dgl/models/detail_detector.h"
#include "dgl/ops/detailer.h"
#include "dgl/ops/face.h"

namespace sd::dgl {
    // Copies a small tensor supplied by a script after checking type, shape and values.
    static std::vector<float> read_floats(const Value& value, const std::vector<int64_t>& shape, const char* name) {
        const auto& tensor = *value.as<sd_tensor_t>();
        if (tensor.type != SD_TENSOR_F32 || tensor.shape() != shape)
            throw std::runtime_error(std::string(name) + " has an unexpected type or shape");
        const auto* data = static_cast<const float*>(tensor.data());
        std::vector<float> result(data, data + tensor.as<float>().numel());
        if (!std::all_of(result.begin(), result.end(), [](float item) { return std::isfinite(item); }))
            throw std::runtime_error(std::string(name) + " must be finite");
        return result;
    }

    static sd::Image face_image(const Value& value) {
        const auto image = image_view(value);
        if (image.channel != 1 && image.channel != 3 && image.channel != 4)
            throw std::runtime_error("faces require a grayscale, RGB or RGBA image");
        return image;
    }

    // Tensor shapes list the innermost axis first: {3, 2} is a 2x3 matrix.
    static sd::AffineMatrix read_matrix(const Value& value) {
        const auto values = read_floats(value, {3, 2}, "matrix");
        sd::AffineMatrix matrix;
        std::copy(values.begin(), values.end(), matrix.begin());
        return matrix;
    }

    // One entry of the list returned by faces::detect.
    static Value face_value(const models::FaceDetection& face) {
        const std::array<float, 4> box{face.box.x1, face.box.y1, face.box.x2, face.box.y2};
        return Value::dict({
            {"box", Value::object(make_tensor(SD_TENSOR_F32, std::vector<int64_t>{4}, box.data(), sizeof(box)))},
            {"landmarks", Value::object(make_tensor(SD_TENSOR_F32, std::vector<int64_t>{2, 5}, face.landmarks.data(), sizeof(face.landmarks)))},
            {"score", Value::literal(double(face.box.confidence))},
        });
    }

    Value detect_faces(Values& args, RunState&) {
        const auto image = face_image(args.at("image"));
        models::DetectionOptions options;
        options.input_size    = int(get_int(args, "input_size"));
        options.confidence    = float(get_number(args, "confidence"));
        options.nms_threshold = float(get_number(args, "nms"));
        // A single face is chosen by position or size, so a limit by confidence must
        // not remove candidates first.
        const auto select      = get_string(args, "select");
        options.max_detections = select == "all" ? int(get_int(args, "max_faces")) : std::numeric_limits<int>::max();
        const auto faces       = object<models::DetailDetector>(args, "detector")->predict_faces(image, options);

        // Reuse the ordering of detections::filter for the selection.
        std::vector<models::DetailDetection> boxes;
        for (const auto& face : faces)
            boxes.push_back(face.box);
        ops::DetectionFilter filter;
        if (select == "center")
            filter.sort_by = ops::DetectionSort::CenterToEdge;
        else if (select == "largest")
            filter.sort_by = ops::DetectionSort::Area;
        auto indices = ops::filter_detection_indices(boxes, int(image.width), int(image.height), filter);
        if (select != "all" && indices.size() > 1)
            indices.resize(1);

        std::vector<Value> result;
        for (const auto index : indices)
            result.push_back(face_value(faces[size_t(index)]));
        return Value::list(std::move(result), Kind::Dict);
    }

    Value dry_run_detect_faces(Values& args, RunState& state) {
        // Run the detector for its memory estimate. Its output reads as zeros, which gives
        // either no face or faces whose landmarks coincide, so the result is not usable.
        detect_faces(args, state);
        // Return one plausible face instead, so that the models that process it are measured too.
        const auto image = face_image(args.at("image"));
        models::FaceDetection face;
        face.box.x2         = float(image.width);
        face.box.y2         = float(image.height);
        face.box.confidence = 1.f;
        face.landmarks      = ops::centered_landmarks(int(image.width), int(image.height));
        return Value::list({face_value(face)}, Kind::Dict);
    }

    Value align_face(Values& args, RunState&) {
        const auto image     = face_image(args.at("image"));
        const auto landmarks = read_floats(args.at("landmarks"), {2, 5}, "landmarks");
        const int size       = int(get_int(args, "size"));
        std::array<float, 10> points;
        std::copy(landmarks.begin(), landmarks.end(), points.begin());
        const auto matrix = ops::face_alignment(points, size);
        std::array<float, 6> values;
        std::copy(matrix.begin(), matrix.end(), values.begin());
        // Use the stored precision for sampling so that paste applies the exact inverse.
        const sd::AffineMatrix stored{values[0], values[1], values[2], values[3], values[4], values[5]};
        return Value::dict({
            {"image", Value::object(ops::align_face(image, stored, size))},
            {"matrix", Value::object(make_tensor(SD_TENSOR_F32, std::vector<int64_t>{3, 2}, values.data(), sizeof(values)))},
        });
    }

    Value paste_face(Values& args, RunState&) {
        return Value::object(ops::paste_face(face_image(args.at("image")), face_image(args.at("face")), read_matrix(args.at("matrix")),
                                             float(get_number(args, "opacity")), float(get_number(args, "feather"))));
    }
}
