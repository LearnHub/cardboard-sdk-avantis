/*
 * Copyright 2026 Avantis Systems Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef CARDBOARD_SDK_RENDERING_EYE_BUFFER_FILTER_H_
#define CARDBOARD_SDK_RENDERING_EYE_BUFFER_FILTER_H_

#include <algorithm>
#include <cstdlib>

#ifdef __ANDROID__
#include <sys/system_properties.h>
#endif

// AVN: How an eye buffer is read when it is drawn to the panel: enlarged, as
// it is rendered smaller than the panel shows it, and sharpened. The OpenGL
// ES 3 distortion pass and the Unity plug-in's reprojection both draw the eye
// buffers to the panel and both use this, so that the picture is the same
// whichever of them draws it.
//
// A fragment shader uses it by defining SAMPLE(uv), which reads the eye
// buffer's colour at a texture coordinate, then including kGlsl, which
// declares the uniforms below and defines
//
//   vec3 SampleEye(highp vec2 uv)
//
// u_TexelSize is the size of one texel of the texture in texture coordinates,
// which is 1 / the texture's size in pixels whatever part of it holds the eye.
// u_Sharpen is the strength from Strength(). At 0 nothing is sharpened, but
// a shader that knows beforehand that it will be 0 does better to leave the
// filter out and call SAMPLE itself: the GPU may not skip what it steps over.
namespace cardboard::rendering::eye_buffer_filter {

// The Unity plug-in's sharpening setting is 0 for none and 0.25 by default.
// The filter's own strength runs from 0 to 1, which this times the setting
// gives.
constexpr float kSettingGain = 3.0f;

// Sharpens each texel against its four neighbours, by an amount that falls
// away where the neighbourhood already spans most of the range, so that edges
// of high contrast (text above all) gain no bright or dark halo while soft
// detail is still brought out. It works on the colours as they are stored,
// encoded for the display. The method is the robust contrast-adaptive
// sharpening (RCAS) of AMD's FidelityFX Super Resolution 1, applied here to
// the eye buffer's texels as it is enlarged. That work carries this notice:
//
//   Copyright (c) 2021 Advanced Micro Devices, Inc. All rights reserved.
//
//   Permission is hereby granted, free of charge, to any person obtaining a
//   copy of this software and associated documentation files (the
//   "Software"), to deal in the Software without restriction, including
//   without limitation the rights to use, copy, modify, merge, publish,
//   distribute, sublicense, and/or sell copies of the Software, and to permit
//   persons to whom the Software is furnished to do so, subject to the
//   following conditions:
//
//   The above copyright notice and this permission notice shall be included
//   in all copies or substantial portions of the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
//   OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
//   MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN
//   NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
//   DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
//   OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE
//   USE OR OTHER DEALINGS IN THE SOFTWARE.
constexpr char kGlsl[] = R"glsl(
uniform vec2 u_TexelSize;
uniform float u_Sharpen;
vec3 SampleEye(highp vec2 uv) {
  vec3 centre = SAMPLE(uv);
  if (u_Sharpen <= 0.0) {
    return centre;
  }
  highp vec2 across = vec2(u_TexelSize.x, 0.0);
  highp vec2 up = vec2(0.0, u_TexelSize.y);
  vec3 below = SAMPLE(uv - up);
  vec3 left = SAMPLE(uv - across);
  vec3 right = SAMPLE(uv + across);
  vec3 above = SAMPLE(uv + up);
  // The limit is found from green alone, which carries most of what the eye
  // takes for brightness, to keep the arithmetic small.
  float lowest = min(min(below.g, left.g), min(right.g, above.g));
  float highest = max(max(below.g, left.g), max(right.g, above.g));
  // The most negative weight the neighbours may take before green would
  // leave the range from 0 to 1.
  float to_floor = min(lowest, centre.g) / max(4.0 * highest, 0.004);
  float to_ceiling =
      (1.0 - max(highest, centre.g)) / min(4.0 * lowest - 4.0, -0.004);
  float weight =
      max(-0.1875, min(max(-to_floor, to_ceiling), 0.0)) * u_Sharpen;
  return (weight * (below + left + right + above) + centre) /
         (4.0 * weight + 1.0);
}
)glsl";

// The exact inverse of the encoding an sRGB surface applies to what is
// written to it, for a shader that must leave colours as they are stored
// when it draws to one.
constexpr char kSrgbToLinearGlsl[] = R"glsl(
vec3 SrgbToLinear(vec3 c) {
  vec3 low = c / 12.92;
  vec3 high = pow((c + 0.055) / 1.055, vec3(2.4));
  return mix(low, high, step(vec3(0.04045), c));
}
)glsl";

// The value for u_Sharpen from the plug-in's sharpening setting, where 0 or
// less is none. On Android, `adb shell setprop debug.avn.cardboard.sharpen
// <setting>` before the app starts replaces the setting, to try strengths
// without a new build.
inline float Strength(float setting) {
#ifdef __ANDROID__
  // Read once: this is called for every refresh.
  static const float replacement = [] {
    char value[92] = {};  // PROP_VALUE_MAX
    return __system_property_get("debug.avn.cardboard.sharpen", value) > 0
               ? static_cast<float>(atof(value))
               : -1.0f;
  }();
  if (replacement >= 0.0f) {
    setting = replacement;
  }
#endif
  return std::min(std::max(setting * kSettingGain, 0.0f), 1.0f);
}

}  // namespace cardboard::rendering::eye_buffer_filter

#endif  // CARDBOARD_SDK_RENDERING_EYE_BUFFER_FILTER_H_
