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
#ifndef CARDBOARD_SDK_RENDERING_EYE_BUFFER_SIZE_H_
#define CARDBOARD_SDK_RENDERING_EYE_BUFFER_SIZE_H_

#include <algorithm>

// AVN: The size Unity renders an eye at, from the size the panel shows it at
// and the plug-in's resolution scale. What tells Unity the size, what
// allocates the eye textures and what draws them to the panel must all agree
// on it, so all of them take it from here.
namespace cardboard::rendering {

// Scaled sizes are rounded to a multiple of this many pixels, which suits the
// tiles a mobile GPU renders in.
constexpr int kEyeBufferSizeMultiple = 16;

// @param full_size Size in pixels of one axis of the eye as the panel shows it.
// @param scale The resolution scale, where 1 is the panel's own size.
// @return The size in pixels to render that axis at: the nearest multiple of
//         kEyeBufferSizeMultiple to the scaled size, and never more than
//         full_size, which is returned as it is when the scale is 1 or more.
inline int ScaledEyeBufferSize(int full_size, float scale) {
  if (full_size <= 0) {
    return 0;
  }
  if (scale >= 1.0f) {
    return full_size;
  }
  const float scaled = static_cast<float>(full_size) * scale;
  const int multiples = static_cast<int>(
      scaled / static_cast<float>(kEyeBufferSizeMultiple) + 0.5f);
  const int rounded = std::max(1, multiples) * kEyeBufferSizeMultiple;
  return std::min(rounded, full_size);
}

}  // namespace cardboard::rendering

#endif  // CARDBOARD_SDK_RENDERING_EYE_BUFFER_SIZE_H_
