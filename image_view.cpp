/** DEM2mosaic: convert a DEM and an OpenSfM reconstruction file to a orthomosaic.
 Copyright (C) 2025-2026 Lab 308, LLC

 This program is free software: you can redistribute it and/or modify
 it under the terms of the GNU Affero General Public License as
 published by the Free Software Foundation, either version 3 of the
 License, or (at your option) any later version.

 This program is distributed in the hope that it will be useful,
 but WITHOUT ANY WARRANTY; without even the implied warranty of
 MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 GNU Affero General Public License for more details.

 You should have received a copy of the GNU Affero General Public License
 along with this program.  If not, see <http://www.gnu.org/licenses/>.
 **/

#include "image_view.h"
#include <opencv2/imgcodecs.hpp>
#include <iostream>
#include <fstream>
#include <nlohmann/json.hpp>
#include <libexif/exif-data.h>
#include <jxl/decode.h>
#include <jxl/decode_cxx.h>
#include <omp.h>
using json = nlohmann::json;

#define EXIF_TAG_CAMERA_LABEL ((ExifTag)0xc7a1)

std::vector<uint8_t> extract_jxl_box(const std::filesystem::path &filepath, const std::string &box_name)
{
    std::vector<uint8_t> box;
    JxlDecoderPtr dec = JxlDecoderMake(nullptr);

    std::ifstream file(filepath, std::ios::binary);
    std::vector<uint8_t> jxl = std::vector<uint8_t>(std::istreambuf_iterator<char>(file),
                                                    std::istreambuf_iterator<char>());

    // We're only interested in the Exif boxes in this example, so don't
    // subscribe to events related to pixel data.
    if (JXL_DEC_SUCCESS != JxlDecoderSubscribeEvents(
                               dec.get(), JXL_DEC_BOX))
    {
        return box;
    }
    bool support_decompression = true;
    if (JXL_DEC_SUCCESS != JxlDecoderSetDecompressBoxes(dec.get(), JXL_TRUE))
    {
        support_decompression = false;
    }

    JxlDecoderSetInput(dec.get(), (uint8_t *)jxl.data(), jxl.size());
    JxlDecoderCloseInput(dec.get());

    const size_t kChunkSize = 65536;
    size_t output_pos = 0;

    for (;;)
    {
        JxlDecoderStatus status = JxlDecoderProcessInput(dec.get());
        if (status == JXL_DEC_ERROR)
        {
            return box;
        }
        else if (status == JXL_DEC_NEED_MORE_INPUT)
        {
            return box;
        }
        else if (status == JXL_DEC_BOX)
        {
            if (!box.empty())
            {
                size_t remaining = JxlDecoderReleaseBoxBuffer(dec.get());
                box.resize(box.size() - remaining);
                // No need to wait for JXL_DEC_SUCCESS or decode other boxes.
                return box;
            }
            JxlBoxType type;
            status = JxlDecoderGetBoxType(dec.get(), type,

#if JPEGXL_MAJOR_VERSION == 0 && JPEGXL_MINOR_VERSION < 10
                                          JXL_BOOL(support_decompression));
#else
                                          TO_JXL_BOOL(support_decompression));
#endif
            if (JXL_DEC_SUCCESS != status)
            {
                return box;
            }
            if (!memcmp(type, box_name.c_str(), 4))
            {
                box.resize(kChunkSize);
                JxlDecoderSetBoxBuffer(dec.get(), box.data(), box.size());
            }
        }
        else if (status == JXL_DEC_BOX_NEED_MORE_OUTPUT)
        {
            size_t remaining = JxlDecoderReleaseBoxBuffer(dec.get());
            output_pos += kChunkSize - remaining;
            box.resize(box.size() + kChunkSize);
            JxlDecoderSetBoxBuffer(dec.get(), box.data() + output_pos,
                                   box.size() - output_pos);
        }
        else if (status == JXL_DEC_SUCCESS)
        {
            if (!box.empty())
            {
                size_t remaining = JxlDecoderReleaseBoxBuffer(dec.get());
                box.resize(box.size() - remaining);
                return box;
            }
            return box;
        }
        else
        {
            return box;
        }
    }
}

JxlBasicInfo extract_jxl_basic_info(const std::filesystem::path &filepath)
{
    JxlBasicInfo info = {};
    JxlDecoderPtr dec = JxlDecoderMake(nullptr);

    std::ifstream file(filepath, std::ios::binary);
    std::vector<uint8_t> jxl = std::vector<uint8_t>(std::istreambuf_iterator<char>(file),
                                                    std::istreambuf_iterator<char>());

    if (JXL_DEC_SUCCESS != JxlDecoderSubscribeEvents(
                               dec.get(), JXL_DEC_BASIC_INFO))
    {
        return info;
    }
    JxlDecoderSetInput(dec.get(), jxl.data(), jxl.size());
    JxlDecoderCloseInput(dec.get());

    for (;;)
    {
        JxlDecoderStatus status = JxlDecoderProcessInput(dec.get());
        if (status == JXL_DEC_ERROR)
        {
            break;
        }
        if (status == JXL_DEC_NEED_MORE_INPUT)
        {
            break;
        }
        if (status == JXL_DEC_BASIC_INFO)
        {
            JxlDecoderGetBasicInfo(dec.get(), &info);
            break;
        }
        if (status == JXL_DEC_SUCCESS)
        {
            break;
        }
    }
    return info;
}

JxlPixelFormat get_pixel_format(const JxlBasicInfo &info)
{
    if (info.exponent_bits_per_sample == 0)
    {
        if (info.bits_per_sample <= 8)
        {
            return JxlPixelFormat{info.num_color_channels, JXL_TYPE_UINT8, JXL_NATIVE_ENDIAN, 0};
        }
        else if (info.bits_per_sample <= 16)
        {
            return JxlPixelFormat{info.num_color_channels, JXL_TYPE_UINT16, JXL_NATIVE_ENDIAN, 0};
        }
    }
    throw std::invalid_argument("Unsupported JXL _image format");
}

int get_opencv_type(const JxlBasicInfo &info)
{
    if (info.num_color_channels == 3 && info.exponent_bits_per_sample == 0)
    {
        if (info.bits_per_sample <= 8)
        {
            return CV_8UC3;
        }
        else if (info.bits_per_sample <= 16)
        {
            return CV_16UC3;
        }
    }
    if (info.num_color_channels == 1 && info.exponent_bits_per_sample == 0)
    {
        if (info.bits_per_sample <= 8)
        {
            return CV_8UC1;
        }
        else if (info.bits_per_sample <= 16)
        {
            return CV_16UC1;
        }
    }
    throw std::invalid_argument("Unsupported JXL image format");
}

cv::Mat read_jxl(const std::filesystem::path &filepath, cv::Mat &mask)
{
    std::ifstream file(filepath, std::ios::binary);
    if (!file)
    {
        std::cout << "Failed to open " << filepath << std::endl;
        return cv::Mat();
    }
    std::vector<uint8_t> jxl = std::vector<uint8_t>(std::istreambuf_iterator<char>(file),
                                                    std::istreambuf_iterator<char>());

    auto dec = JxlDecoderMake(nullptr);
    if (JXL_DEC_SUCCESS !=
        JxlDecoderSubscribeEvents(dec.get(), JXL_DEC_BASIC_INFO |
                                                 JXL_DEC_COLOR_ENCODING |
                                                 JXL_DEC_FULL_IMAGE))
    {
        std::cout << "JxlDecoderSubscribeEvents failed" << std::endl;
        return cv::Mat();
    }

    JxlBasicInfo info;
    JxlPixelFormat format;

    JxlDecoderSetInput(dec.get(), (uint8_t *)jxl.data(), jxl.size());

    cv::Mat img;
    std::vector<uint8_t> icc_profile;

    for (;;)
    {
        JxlDecoderStatus status = JxlDecoderProcessInput(dec.get());

        if (status == JXL_DEC_ERROR)
        {
            std::cout << "Decoder error" << std::endl;
            return cv::Mat();
        }
        else if (status == JXL_DEC_NEED_MORE_INPUT)
        {
            std::cout << "Error, already provided all input" << std::endl;
            return cv::Mat();
        }
        else if (status == JXL_DEC_BASIC_INFO)
        {
            if (JXL_DEC_SUCCESS != JxlDecoderGetBasicInfo(dec.get(), &info))
            {
                std::cout << "JxlDecoderGetBasicInfo failed" << std::endl;
                return cv::Mat();
            }
            format = get_pixel_format(info);
            img = cv::Mat(info.ysize, info.xsize, get_opencv_type(info));
        }
        else if (status == JXL_DEC_COLOR_ENCODING)
        {
            // Get the ICC color profile of the pixel data
            size_t icc_size;
#if JPEGXL_MAJOR_VERSION == 0 && JPEGXL_MINOR_VERSION < 10
            if (JXL_DEC_SUCCESS !=
                JxlDecoderGetICCProfileSize(dec.get(), &format, JXL_COLOR_PROFILE_TARGET_DATA,
                                            &icc_size))
#else
            if (JXL_DEC_SUCCESS !=
                JxlDecoderGetICCProfileSize(dec.get(), JXL_COLOR_PROFILE_TARGET_DATA,
                                            &icc_size))
#endif
            {
                std::cout << "JxlDecoderGetICCProfileSize failed" << std::endl;
                return cv::Mat();
            }
            icc_profile.resize(icc_size);
#if JPEGXL_MAJOR_VERSION == 0 && JPEGXL_MINOR_VERSION < 10
            if (JXL_DEC_SUCCESS != JxlDecoderGetColorAsICCProfile(
                                       dec.get(), &format, JXL_COLOR_PROFILE_TARGET_DATA,
                                       icc_profile.data(), icc_profile.size()))
#else
            if (JXL_DEC_SUCCESS != JxlDecoderGetColorAsICCProfile(
                                       dec.get(), JXL_COLOR_PROFILE_TARGET_DATA,
                                       icc_profile.data(), icc_profile.size()))
#endif
            {
                std::cout << "JxlDecoderGetColorAsICCProfile failed" << std::endl;
                return cv::Mat();
            }
        }
        else if (status == JXL_DEC_NEED_IMAGE_OUT_BUFFER)
        {
            size_t buffer_size;
            auto res = JxlDecoderImageOutBufferSize(dec.get(), &format, &buffer_size);
            if (JXL_DEC_SUCCESS != res)
            {
                std::cout << "JxlDecoderImageOutBufferSize failed " << res << std::endl;
                // return cv::Mat();
            }
            size_t pixels_buffer_size = img.elemSize() * img.total();

            if (buffer_size != pixels_buffer_size)
            {
                std::cout << "Invalid out buffer size " << buffer_size << " " << pixels_buffer_size << std::endl;
                // return cv::Mat();
            }
            if (JXL_DEC_SUCCESS != JxlDecoderSetImageOutBuffer(dec.get(), &format,
                                                               static_cast<void *>(img.data),
                                                               pixels_buffer_size))
            {
                std::cout << "JxlDecoderSetImageOutBuffer failed" << std::endl;
                return cv::Mat();
            }

            if (info.num_extra_channels > 0)
            {
                JxlPixelFormat alpha_format{info.num_color_channels, JXL_TYPE_UINT8, JXL_NATIVE_ENDIAN, 0};
                auto res = JxlDecoderExtraChannelBufferSize(dec.get(), &alpha_format, &buffer_size, 0);
                if (JXL_DEC_SUCCESS != res)
                {
                    std::cout << "JxlDecoderExtraChannelBufferSize failed " << res << std::endl;
                    mask = cv::Mat();
                    continue;
                }
                pixels_buffer_size = info.ysize * info.xsize;
                if (buffer_size != pixels_buffer_size)
                {
                    std::cout << "Invalid out buffer size " << buffer_size << " " << pixels_buffer_size << std::endl;
                    mask = cv::Mat();
                    continue;
                }
                mask = cv::Mat(info.ysize, info.xsize, CV_8U);
                if (JXL_DEC_SUCCESS != JxlDecoderSetExtraChannelBuffer(dec.get(), &alpha_format,
                                                                       static_cast<void *>(mask.data),
                                                                       pixels_buffer_size, 0))
                {
                    std::cout << "JxlDecoderSetExtraChannelBuffer failed" << std::endl;
                    mask = cv::Mat();
                    continue;
                }
            }
        }
        else if (status == JXL_DEC_FULL_IMAGE)
        {
        }
        else if (status == JXL_DEC_SUCCESS)
        {
            return img;
        }
        else
        {
            std::cout << "Unknown decoder status" << std::endl;
            return cv::Mat();
        }
    }
    return cv::Mat();
}

std::optional<std::string> exif_read_string_tag(ExifData *exif, ExifIfd ifd, ExifTag tag)
{
    ExifEntry *entry = exif_content_get_entry(exif->ifd[ifd], tag);
    if (!entry)
    {
        return std::nullopt;
    }
    char buf[1024];
    exif_entry_get_value(entry, buf, sizeof(buf));
    return std::string(buf);
}

std::string extract_serial_number_and_channels(const std::filesystem::path jxl, size_t &num_channels, std::string &spectral_band, int &bit_depth)
{
    JxlBasicInfo info = extract_jxl_basic_info(jxl);
    num_channels = info.num_color_channels;
    bit_depth = info.bits_per_sample;

    std::vector<uint8_t> raw = extract_jxl_box(jxl, "Exif");

    std::vector<uint8_t> raw_shifted(raw.size() + 2, 0);
    raw_shifted[0] = 'E';
    raw_shifted[1] = 'x';
    raw_shifted[2] = 'i';
    raw_shifted[3] = 'f';
    std::copy(raw.begin() + 4, raw.end(), raw_shifted.begin() + 6);
    ExifData *exif = exif_data_new();
    if (!exif)
    {
        return "";
    }
    exif_data_load_data(exif, raw_shifted.data(), raw_shifted.size());

    std::string maker_note_str = exif_read_string_tag(exif, EXIF_IFD_EXIF, (ExifTag)EXIF_TAG_MAKER_NOTE).value_or("");
    try
    {
        json maker_note = json::parse(maker_note_str);
        spectral_band = maker_note["spectral_band"];
    }
    catch (const std::exception &e)
    {
    }

    return exif_read_string_tag(exif, EXIF_IFD_EXIF, EXIF_TAG_BODY_SERIAL_NUMBER).value_or("") +
           exif_read_string_tag(exif, EXIF_IFD_0, EXIF_TAG_CAMERA_LABEL).value_or("");
}

void ImageView::initializeCameraPos(const Eigen::Vector3f &trans, const Eigen::Matrix<float, 3, 3> &rot)
{
    pos[0] = -rot(0, 1) * trans[0] - rot(1, 0) * trans[1] - rot(2, 0) * trans[2];
    pos[1] = -rot(0, 1) * trans[0] - rot(1, 1) * trans[1] - rot(2, 1) * trans[2];
    pos[2] = -rot(0, 2) * trans[0] - rot(1, 2) * trans[1] - rot(2, 2) * trans[2];
}

void ImageView::initializeViewDir(const Eigen::Matrix<float, 3, 3> &rot)
{
    viewdir[0] = rot(2, 0);
    viewdir[1] = rot(2, 1);
    viewdir[2] = rot(2, 2);
}

void ImageView::initializeWorldToCam(const Eigen::Vector3f &trans, const Eigen::Matrix<float, 3, 3> &rot)
{
    _world_to_cam(0, 0) = rot(0, 0);
    _world_to_cam(0, 1) = rot(0, 1);
    _world_to_cam(0, 2) = rot(0, 2);
    _world_to_cam(0, 3) = trans[0];
    _world_to_cam(1, 0) = rot(1, 0);
    _world_to_cam(1, 1) = rot(1, 1);
    _world_to_cam(1, 2) = rot(1, 2);
    _world_to_cam(1, 3) = trans[1];
    _world_to_cam(2, 0) = rot(2, 0);
    _world_to_cam(2, 1) = rot(2, 1);
    _world_to_cam(2, 2) = rot(2, 2);
    _world_to_cam(2, 3) = trans[2];
    _world_to_cam(3, 0) = 0.0f;
    _world_to_cam(3, 1) = 0.0f;
    _world_to_cam(3, 2) = 0.0f;
    _world_to_cam(3, 3) = 1.0f;
}

Eigen::Matrix<float, 3, 3> get_rotation_matrix(const Eigen::Vector3f &rotation)
{
    float len = rotation.norm();
    Eigen::Matrix<float, 3, 3> K;
    K(0, 0) = 0;
    K(0, 1) = -rotation[2] / len;
    K(0, 2) = rotation[1] / len;
    K(1, 0) = rotation[2] / len;
    K(1, 1) = 0;
    K(1, 2) = -rotation[0] / len;
    K(2, 0) = -rotation[1] / len;
    K(2, 1) = rotation[0] / len;
    K(2, 2) = 0;
    Eigen::Matrix<float, 3, 3> I = Eigen::Matrix<float, 3, 3>::Identity();
    return I + K * sin(len) + K * K * (1 - cos(len));
}

ImageView::ImageView(std::size_t id, const Eigen::Vector3f &translation,
                     const Eigen::Vector3f &rotation,
                     double capture_time,
                     std::shared_ptr<Undistorter> undistorter,
                     const std::filesystem::path &image_file)
    : id(id), image_file(image_file), _capture_time(capture_time), _undistorter(undistorter)
{
    Eigen::Matrix<float, 3, 3> rotation_matrix = get_rotation_matrix(rotation);
    initializeCameraPos(translation, rotation_matrix);
    initializeViewDir(rotation_matrix);
    initializeWorldToCam(translation, rotation_matrix);

    _weight_br = cv::Mat(_tile_width, _tile_width, CV_32F);
    for (size_t i = 0; i < _tile_width; i++)
    {
        float y = (i + 0.5) / _tile_width;
        for (size_t j = 0; j < _tile_width; j++)
        {
            float x = (j + 0.5) / _tile_width;
            _weight_br.at<float>(i, j) = x * y;
        }
    }
    _weight_br = _weight_br / cv::sum(_weight_br)[0];

    cv::rotate(_weight_br, _weight_tl, cv::ROTATE_180);
    cv::rotate(_weight_br, _weight_tr, cv::ROTATE_90_COUNTERCLOCKWISE);
    cv::rotate(_weight_br, _weight_bl, cv::ROTATE_90_CLOCKWISE);

    _serial_number = extract_serial_number_and_channels(image_file, _num_channels, _spectral_band, _bit_depth);
}

cv::Point2f ImageView::get_pixel_coords(Eigen::Vector3f const &vertex) const
{
    Eigen::Vector4f ray_cam = _world_to_cam * Eigen::Vector4f(vertex[0], vertex[1], vertex[2], 1.0f);
    ray_cam /= ray_cam[2];
    float ray_xy_length = hypotf(ray_cam[0], ray_cam[1]);
    if (ray_xy_length > _undistorter->MaxXYLength())
    {
        ray_cam[0] *= _undistorter->MaxXYLength() / ray_xy_length;
        ray_cam[1] *= _undistorter->MaxXYLength() / ray_xy_length;
    }
    return _undistorter->GetPixelCoords(cv::Point3f(ray_cam[0], ray_cam[1], ray_cam[2]));
}

std::vector<cv::Point2f> ImageView::get_pixel_coords(const std::vector<Eigen::Vector3f> &vertices) const
{
    std::vector<cv::Point2f> pixels;
    for (const auto &vertex : vertices)
    {
        pixels.push_back(get_pixel_coords(vertex));
    }
    return pixels;
}

cv::Mat get_tile(const std::vector<cv::Point2f> &corners, cv::Mat img, size_t tile_width, const std::vector<float> &scale,
                 int interp_type, int border_mode, bool preserve_max, bool force_16_bit)
{
    std::vector<cv::Point2f> tile_corners;
    tile_corners.push_back(cv::Point2f(-0.5, -0.5));
    tile_corners.push_back(cv::Point2f(tile_width - 0.5, -0.5));
    tile_corners.push_back(cv::Point2f(tile_width - 0.5, tile_width - 0.5));
    tile_corners.push_back(cv::Point2f(-0.5, tile_width - 0.5));

    cv::Mat warp = cv::getPerspectiveTransform(corners, tile_corners);
    cv::Mat tile(tile_width, tile_width, img.type());
    cv::warpPerspective(img, tile, warp, tile.size(), interp_type, border_mode);
    if (!scale.empty())
    {
        if (img.channels() == 3 && scale.size() == 3)
        {
            if (force_16_bit)
            {
                cv::multiply(tile, cv::Scalar(scale[0], scale[1], scale[2]), tile, 1, CV_16UC3);
            }
            else
            {
                cv::multiply(tile, cv::Scalar(scale[0], scale[1], scale[2]), tile, 1, tile.type());
            }
        }
        else if (img.channels() == 1 && scale.size() == 1)
        {
            if (force_16_bit)
            {
                tile.convertTo(tile, CV_16U, scale[0]);
            }
            else
            {
                tile *= scale[0];
            }
        }
        else
        {
            throw std::invalid_argument("Can't scale image, wrong number of channels");
        }
    }

    if (preserve_max)
    {
        if (tile.type() != CV_8UC1 && tile.type() != CV_16UC1)
        {
            std::cout << "Cannot preserve max, _image type unsupported: " << tile.type() << std::endl;
            return tile;
        }
        float max_edge_length = 0;
        for (int i = 0; i < 4; i++)
        {
            float edge_length = cv::norm(corners[(i + 1) % 4] - corners[i]);
            max_edge_length = std::max(edge_length, max_edge_length);
        }
        int temp_width = ceil(1.414 * max_edge_length);
        tile_corners[0] = cv::Point2f(-0.5, -0.5);
        tile_corners[1] = cv::Point2f(temp_width - 0.5, -0.5);
        tile_corners[2] = cv::Point2f(temp_width - 0.5, temp_width - 0.5);
        tile_corners[3] = cv::Point2f(-0.5, temp_width - 0.5);
        warp = cv::getPerspectiveTransform(corners, tile_corners);
        cv::Mat max_preserving_tile(temp_width, temp_width, img.type());
        cv::warpPerspective(img, max_preserving_tile, warp, max_preserving_tile.size(), cv::INTER_NEAREST, cv::BORDER_CONSTANT);
        cv::Point max_loc;
        double max_val;
        cv::minMaxLoc(max_preserving_tile, NULL, &max_val, NULL, &max_loc);
        int i = round((max_loc.y + 0.5) * (float)tile_width / (float)temp_width - 0.5);
        int j = round((max_loc.x + 0.5) * (float)tile_width / (float)temp_width - 0.5);
        if (tile.type() == CV_16UC1)
        {
            // std::cout << "tile width: " << tile_width << ", max " << max_val << " at " << max_loc << ": (" << i << "," << j << "), was " << (int)tile.at<uint16_t>(i, j) << std::endl;
            tile.at<uint16_t>(i, j) = max_val;
        }
        else if (tile.type() == CV_8UC1)
        {
            // std::cout << "tile width: " << tile_width << ", max " << max_val << " at " << max_loc << ": (" << i << "," << j << "), was " << (int)tile.at<uint8_t>(i, j) << std::endl;
            tile.at<uint8_t>(i, j) = max_val;
        }
    }

    return tile;
}

cv::Mat ImageView::GetTile(const std::vector<cv::Point2f> &corners, int interp_type, int border_mode, bool preserve_max, bool force_16_bit) const
{
    return get_tile(corners, _image, _tile_width, _scale, interp_type, border_mode, preserve_max, force_16_bit);
}

void ImageView::SetScale(const std::vector<float> &scale)
{
    _scale = scale;
}

std::vector<float> ImageView::GetScale() const
{
    return _scale;
}

size_t ImageView::NumChannels() const
{
    return _num_channels;
}

int ImageView::BitDepth() const
{
    return _bit_depth;
}

bool ImageView::IsLwir() const
{
    return (_spectral_band == "LWIR") || (_spectral_band.empty() && _num_channels == 1);
}

bool ImageView::IsImageLoaded() const
{
    return !_image.empty();
}

void ImageView::LoadMaxVal(void)
{
    if (!IsImageLoaded())
    {
        throw std::runtime_error("ImageView::load_image() must be called before ImageView::LoadMaxVal()");
    }

    double high;
    cv::minMaxLoc(_image, nullptr, &high, nullptr, nullptr);
    _max_val = high;
}

uint16_t ImageView::GetMaxVal(void) const
{
    if (!_max_val)
    {
        throw std::runtime_error("ImageView::LoadMaxVal() must be called before ImageView::GetMaxVal()");
    }
    return *_max_val;
}

std::filesystem::path ImageView::ImagePath() const
{
    return image_file;
}

inline float quad_area(const std::vector<cv::Point2f> &corners)
{
    if (corners.size() != 4)
    {
        return 0.0;
    }
    return 0.5 * (corners[0].x * corners[1].y - corners[0].y * corners[1].x + corners[1].x * corners[2].y - corners[1].y * corners[2].x + corners[2].x * corners[3].y - corners[2].y * corners[3].x + corners[3].x * corners[0].y - corners[3].y * corners[0].x);
}

inline bool quad_good(const std::vector<cv::Point2f> &corners)
{
    double z1 = (corners[1].x - corners[0].x) * (corners[2].y - corners[1].y) - (corners[2].x - corners[1].x) * (corners[1].y - corners[0].y);
    double z2 = (corners[2].x - corners[1].x) * (corners[3].y - corners[2].y) - (corners[3].x - corners[2].x) * (corners[2].y - corners[1].y);
    double z3 = (corners[3].x - corners[2].x) * (corners[0].y - corners[3].y) - (corners[0].x - corners[3].x) * (corners[3].y - corners[2].y);
    double z4 = (corners[0].x - corners[3].x) * (corners[1].y - corners[0].y) - (corners[1].x - corners[0].x) * (corners[0].y - corners[3].y);
    return z1 > 0 && z2 > 0 && z3 > 0 && z4 > 0;
}

bool ImageView::valid_pixel(cv::Point2f pixel) const
{
    return pixel.x >= 0 && pixel.x <= _image.cols - 1 && pixel.y >= 0 && pixel.y <= _image.rows - 1;
}

std::size_t ImageView::get_id(void) const
{
    return id;
}

Eigen::Vector3f ImageView::get_pos(void) const
{
    return pos;
}

Eigen::Vector3f ImageView::get_viewing_direction(void) const
{
    return viewdir;
}

bool ImageView::inside(const std::vector<cv::Point2f> &corners) const
{
    for (const auto &corner : corners)
    {
        if (!valid_pixel(corner))
        {
            return false;
        }
    }
    return true;
}

bool ImageView::intersects(const std::vector<cv::Point2f> &corners) const
{
    for (const auto &corner : corners)
    {
        if (valid_pixel(corner))
        {
            return true;
        }
    }
    return false;
}

void ImageView::load_image(void)
{
    _image = read_jxl(image_file, _mask);
    if (_mask.empty())
    {
        _mask = 255 * cv::Mat::ones(_image.rows, _image.cols, CV_8UC1);
    }
}

void ImageView::release_image(void)
{
    _image.release();
    _mask.release();
}

void ImageView::get_face_info(const std::vector<cv::Point2f> &corners,
                              QuadInfo *face_info) const
{
    assert(!_image.empty());
    face_info->fully_visible = false;
    face_info->quality = false;

    if (!quad_good(corners))
    {
        return;
    }

    float area = quad_area(corners);

    if (area < std::numeric_limits<float>::epsilon())
    {
        return;
    }

    float gmi = 0;
    constexpr bool preserve_max = false;
    constexpr bool force_16_bit = false;
    cv::Mat tile = GetTile(corners, cv::INTER_LINEAR, cv::BORDER_REPLICATE, preserve_max, force_16_bit);

    face_info->tl.reserve(tile.channels());
    face_info->tr.reserve(tile.channels());
    face_info->br.reserve(tile.channels());
    face_info->bl.reserve(tile.channels());

    cv::Mat mask = get_tile(corners, _mask, _tile_width, _scale,
                            cv::INTER_NEAREST, cv::BORDER_CONSTANT, preserve_max, force_16_bit);
    if (mask.channels() == 3 || mask.type() != CV_8U)
    {
        throw std::runtime_error("bad mask format");
    }
    face_info->num_valid_pixels = cv::countNonZero(mask);
    if (face_info->num_valid_pixels == 0)
    {
        return;
    }
    face_info->fully_visible = (face_info->num_valid_pixels == _tile_width * _tile_width);

    cv::Mat tile_f;
    tile.convertTo(tile_f, CV_32F);
    std::vector<cv::Mat> tile_channels;
    cv::split(tile_f, tile_channels);
    if (face_info->fully_visible)
    {
        for (const auto &tile_channel : tile_channels)
        {
            face_info->tl.push_back(_weight_tl.dot(tile_channel));
            face_info->tr.push_back(_weight_tr.dot(tile_channel));
            face_info->br.push_back(_weight_br.dot(tile_channel));
            face_info->bl.push_back(_weight_bl.dot(tile_channel));
        }

        face_info->tl_w = 1;
        face_info->tr_w = 1;
        face_info->br_w = 1;
        face_info->bl_w = 1;
    }
    else
    {
        cv::Mat weight_tl, weight_tr, weight_br, weight_bl;
        _weight_tl.copyTo(weight_tl, mask);
        _weight_tr.copyTo(weight_tr, mask);
        _weight_br.copyTo(weight_br, mask);
        _weight_bl.copyTo(weight_bl, mask);

        for (const auto &tile_channel : tile_channels)
        {
            face_info->tl.push_back(weight_tl.dot(tile_channel));
            face_info->tr.push_back(weight_tr.dot(tile_channel));
            face_info->br.push_back(weight_br.dot(tile_channel));
            face_info->bl.push_back(weight_bl.dot(tile_channel));
        }

        face_info->tl_w = cv::sum(weight_tl)[0];
        face_info->tr_w = cv::sum(weight_tr)[0];
        face_info->br_w = cv::sum(weight_br)[0];
        face_info->bl_w = cv::sum(weight_bl)[0];
    }

    if (!face_info->fully_visible)
    {
        return;
    }

    cv::Mat grad_x;
    cv::Mat grad_y;
    cv::Sobel(tile, grad_x, CV_32F, 1, 0);
    cv::Sobel(tile, grad_y, CV_32F, 0, 1);
    cv::multiply(grad_x, grad_x, grad_x);
    cv::multiply(grad_y, grad_y, grad_y);
    // cv::sqrt(grad_x + grad_y, grad_x);
    gmi = cv::mean(1 - 1 / ((grad_x + grad_y) / 32 + 1))[0];

    face_info->quality = gmi * area / tile.rows / tile.cols;
}

double ImageView::get_capture_time() const
{
    return _capture_time;
}
std::string ImageView::get_serial_number() const
{
    return _serial_number;
}

std::shared_ptr<Undistorter> create_undistorter_brown(const json &cam)
{
    double fx = cam["focal_x"];
    double fy = cam["focal_y"];
    double cx = cam["c_x"];
    double cy = cam["c_y"];
    size_t width = cam["width"];
    size_t height = cam["height"];
    std::vector<double> dist_coeffs;
    dist_coeffs.push_back(cam["k1"]);
    dist_coeffs.push_back(cam["k2"]);
    dist_coeffs.push_back(cam["p1"]);
    dist_coeffs.push_back(cam["p2"]);
    dist_coeffs.push_back(cam["k3"]);
    return std::make_shared<Undistorter>(fx, fy, cx, cy, width, height, dist_coeffs, false);
}

std::shared_ptr<Undistorter> create_undistorter_perspective(const json &cam)
{
    double f = cam["focal"];
    size_t width = cam["width"];
    size_t height = cam["height"];
    std::vector<double> dist_coeffs;
    dist_coeffs.push_back(cam["k1"]);
    dist_coeffs.push_back(cam["k2"]);
    dist_coeffs.push_back(0);
    dist_coeffs.push_back(0);
    return std::make_shared<Undistorter>(f, f, 0.0, 0.0, width, height, dist_coeffs, false);
}

std::shared_ptr<Undistorter> create_undistorter_fisheye(const json &cam)
{
    double fx = cam["focal_x"];
    double fy = cam["focal_y"];
    double cx = cam["c_x"];
    double cy = cam["c_y"];
    size_t width = cam["width"];
    size_t height = cam["height"];
    std::vector<double> dist_coeffs;
    dist_coeffs.push_back(cam["k1"]);
    dist_coeffs.push_back(cam["k2"]);
    dist_coeffs.push_back(cam["k3"]);
    dist_coeffs.push_back(cam["k4"]);
    return std::make_shared<Undistorter>(fx, fy, cx, cy, width, height, dist_coeffs, true);
}

std::shared_ptr<Undistorter> create_undistorter(const json &cam)
{
    if (cam["projection_type"] == "brown")
    {
        return create_undistorter_brown(cam);
    }
    else if (cam["projection_type"] == "perspective")
    {
        return create_undistorter_perspective(cam);
    }
    else if (cam["projection_type"] == "fisheye_opencv")
    {
        return create_undistorter_fisheye(cam);
    }
    throw std::invalid_argument(std::string("invalid projection type: ") + std::string(cam["projection_type"]));
}

std::vector<ImageView> generate_image_views(const std::filesystem::path &json_file)
{
    std::ifstream f(json_file);
    json data = json::parse(f);

    std::vector<ImageView> image_views;
    std::map<std::string, std::shared_ptr<Undistorter>> undistorters;

    for (auto &[key, value] : data[0]["cameras"].items())
    {
        undistorters[key] = create_undistorter(value);
    }

    std::vector<std::string> keys;
    std::vector<json> values;
    for (auto &[key, value] : data[0]["shots"].items())
    {
        keys.push_back(key);
        values.push_back(value);
    }

#pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < keys.size(); ++i)
    {
        const std::string &key = keys[i];
        const auto &value = values[i];
        Eigen::Vector3f translation(value["translation"][0], value["translation"][1], value["translation"][2]);
        Eigen::Vector3f rotation(value["rotation"][0], value["rotation"][1], value["rotation"][2]);
        double capture_time = value["capture_time"];
        std::filesystem::path image_path = json_file.parent_path() / std::filesystem::path("images") / key;
        ImageView image_view(i, translation, rotation, capture_time, undistorters[value["camera"]], image_path);
#pragma omp critical
        image_views.emplace_back(image_view);
    }
    std::sort(image_views.begin(), image_views.end(), [](const ImageView &a, const ImageView &b)
              { return a.get_id() < b.get_id(); });
    return image_views;
}

std::optional<double> get_mean_time(const std::vector<ImageView> &image_views)
{
    double sum = 0.0;
    int num = 0;
    for (const auto &image_view : image_views)
    {
        double capture_time = image_view.get_capture_time();
        if (capture_time > 1)
        {
            sum += capture_time;
            num++;
        }
    }
    if (num == 0)
    {
        return std::nullopt;
    }
    return sum / num;
}

float quad_brightness(const QuadInfo &quad_info, int channel)
{
    return (quad_info.tl[channel] + quad_info.tr[channel] + quad_info.br[channel] + quad_info.bl[channel]) /
           (quad_info.tl_w + quad_info.tr_w + quad_info.br_w + quad_info.bl_w);
}
