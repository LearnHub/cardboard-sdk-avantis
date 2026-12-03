/*
 * Copyright 2020 Google LLC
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
 *
 * #gles3 - This file is only needed if OpenGL ES 3.0 support is desired. Delete
 * the contents of this file if OpenGL ES 3.0 support is not needed.
 */
#include <array>
#include <string>
#include <vector>

#ifdef CARDBOARD_USE_CUSTOM_GL_BINDINGS
// If required, add a configuration header file with the OpenGL ES 3.0 binding
// customization.
#include "opengl_es3_custom_bindings.h"
#else
#ifdef __ANDROID__
#include <GLES3/gl3.h>
#endif
#ifdef __APPLE__
#include <OpenGLES/ES3/gl.h>
#endif
#ifdef __ANDROID__
#include <GLES2/gl2ext.h>
#endif
#endif  // CARDBOARD_USE_CUSTOM_GL_BINDINGS
#include "distortion_renderer.h"
#include "include/cardboard.h"
#include "rendering/eye_buffer_filter.h"
#include "rendering/eye_buffer_size.h"
#include "util/is_arg_null.h"
#include "util/is_initialized.h"
#include "util/logging.h"

namespace {

    static std::array<GLuint, 2> upscale_tex = {0, 0};

    // AVN: No precision is given, so the texture coordinates are highp: at
    // mediump they need not tell neighbouring texels of an eye buffer apart.
    constexpr const char* kDistortionVertexShader =
    R"glsl(#version 300 es
    layout (location = 0) in vec2 a_Position;
    layout (location = 1) in vec2 a_TexCoords;
    out highp vec2 v_TexCoords;

    void main() {
      gl_Position = vec4(a_Position, 0, 1);
      v_TexCoords = a_TexCoords;
    })glsl";

    // AVN: The fragment shaders for a GL_TEXTURE_2D are in three parts: a
    // header that defines SAMPLE(uv) to read the eye buffer, the filter that
    // enlarges and sharpens it, which the Unity plug-in's reprojection uses
    // too (eye_buffer_filter.h), and a body.

    // One texture for each eye (multi-pass).
    constexpr const char* kDistortionFragmentHeaderTexture2D =
    R"glsl(#version 300 es
    precision mediump float;
    uniform sampler2D u_Texture;
    #define SAMPLE(uv) texture(u_Texture, uv).rgb
    )glsl";

    constexpr const char* kDistortionFragmentBodyTexture2D =
    R"glsl(
    uniform vec2  u_Start;
    uniform vec2  u_End;
    uniform vec2  u_Scale;       // part of the texture that holds the eye

    in highp vec2 v_TexCoords;
    out vec4 o_FragColor;

    void main() {
      highp vec2 coords = (u_Start + v_TexCoords * (u_End - u_Start)) * u_Scale;
      o_FragColor = vec4(clamp(SampleEye(coords), 0.0, 1.0), 1.0);
    })glsl";

    // One texture of two layers for both eyes (single-pass).
    constexpr const char* kDistortionFragmentHeaderTexture2DArray =
    R"glsl(#version 300 es
    precision mediump float;
    precision mediump sampler2DArray;
    uniform sampler2DArray u_TextureArray;
    uniform int   u_SliceIndex;
    #define SAMPLE(uv) texture(u_TextureArray, vec3(uv, float(u_SliceIndex))).rgb
    )glsl";

    // The colours are written to Unity's surface, which is an sRGB one and
    // encodes what it is given. They are already encoded, so the encoding is
    // undone first, exactly, and they reach the panel as they were rendered.
    constexpr const char* kDistortionFragmentBodyTexture2DArray =
    R"glsl(
    uniform vec2  u_Start;
    uniform vec2  u_End;
    uniform vec2  u_Scale;       // part of the texture that holds the eye

    in highp vec2 v_TexCoords;
    out vec4 o_FragColor;

    void main() {
      highp vec2 coords = (u_Start + v_TexCoords * (u_End - u_Start)) * u_Scale;
      vec3 c = clamp(SampleEye(coords), 0.0, 1.0);
      o_FragColor = vec4(SrgbToLinear(c), 1.0);
    })glsl";

#ifdef __ANDROID__
constexpr const char* kDistortionFragmentShaderTextureExternalOes =
    R"glsl(
    #extension GL_OES_EGL_image_external : require
    precision mediump float;

    uniform samplerExternalOES u_Texture;
    uniform vec2 u_Start;
    uniform vec2 u_End;
    varying vec2 v_TexCoords;

    void main() {
      vec2 coords = u_Start + v_TexCoords * (u_End - u_Start);
      gl_FragColor = texture2D(u_Texture, coords);
    })glsl";
#endif

void CheckGlError(const char* label) {
  int gl_error = glGetError();
  if (gl_error != GL_NO_ERROR) {
    CARDBOARD_LOGE("GL error %s: %d", label, gl_error);
  }
}

GLuint LoadShader(GLenum shader_type, const char* source) {
  GLuint shader = glCreateShader(shader_type);
  glShaderSource(shader, 1, &source, nullptr);
  glCompileShader(shader);
  CheckGlError("glCompileShader");
  GLint result = GL_FALSE;
  glGetShaderiv(shader, GL_COMPILE_STATUS, &result);
  if (result == GL_FALSE) {
    int log_length;
    glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &log_length);
    if (log_length == 0) {
      return 0;
    }

    std::vector<char> log_string(log_length);
    glGetShaderInfoLog(shader, log_length, nullptr, log_string.data());
    CARDBOARD_LOGE("Could not compile shader of type %d: %s", shader_type,
                   log_string.data());

    shader = 0;
  }

  return shader;
}

GLuint CreateProgram(const char* vertex, const char* fragment) {
  GLuint vertex_shader = LoadShader(GL_VERTEX_SHADER, vertex);
  if (vertex_shader == 0) {
    return 0;
  }

  GLuint fragment_shader = LoadShader(GL_FRAGMENT_SHADER, fragment);
  if (fragment_shader == 0) {
    return 0;
  }

  GLuint program = glCreateProgram();

  glAttachShader(program, vertex_shader);
  glAttachShader(program, fragment_shader);
  glLinkProgram(program);
  CheckGlError("glLinkProgram");

  GLint result = GL_FALSE;
  glGetProgramiv(program, GL_LINK_STATUS, &result);
  if (result == GL_FALSE) {
    int log_length;
    glGetProgramiv(program, GL_INFO_LOG_LENGTH, &log_length);
    if (log_length == 0) {
      return 0;
    }

    std::vector<char> log_string(log_length);
    glGetShaderInfoLog(program, log_length, nullptr, log_string.data());
    CARDBOARD_LOGE("Could not compile program: %s", log_string.data());

    return 0;
  }

  glDetachShader(program, vertex_shader);
  glDetachShader(program, fragment_shader);
  glDeleteShader(vertex_shader);
  glDeleteShader(fragment_shader);
  CheckGlError("GlCreateProgram");

  return program;
}

}  // namespace

namespace XRRendering {
    extern int g_full_width;
    extern int g_full_height;
    extern int g_texture_width;
    extern int g_texture_height;
    extern float g_eye_internal_scale;
    extern float g_sharpening_value;
}

namespace cardboard::rendering {

// @brief OpenGL ES 3.0 concrete implementation of DistortionRenderer.
class OpenGlEs3DistortionRenderer : public DistortionRenderer {
 public:
  OpenGlEs3DistortionRenderer(
      const CardboardOpenGlEsDistortionRendererConfig* config)
      : vertices_vbo_{0, 0},
        uvs_vbo_{0, 0},
        elements_vbo_{0, 0},
        elements_count_{0, 0},
        eye_texture_type_{GL_TEXTURE_2D} {
    const char* fragment_shader;

    is_single_pass_ = config->single_pass;
    // AVN: The shaders that enlarge and sharpen the eye buffers.
    namespace filter = cardboard::rendering::eye_buffer_filter;
    const std::string fragment_2d =
        std::string(kDistortionFragmentHeaderTexture2D) +
        filter::kGlsl + kDistortionFragmentBodyTexture2D;
    const std::string fragment_2d_array =
        std::string(kDistortionFragmentHeaderTexture2DArray) +
        filter::kGlsl + filter::kSrgbToLinearGlsl +
        kDistortionFragmentBodyTexture2DArray;
    switch (config->texture_type)
    {
      case kGlTexture2D:
        fragment_shader = config->single_pass
        ? fragment_2d_array.c_str()
        : fragment_2d.c_str();
        eye_texture_type_ = GL_TEXTURE_2D;
        break;
#ifdef __ANDROID__
      case kGlTextureExternalOes:
        fragment_shader = kDistortionFragmentShaderTextureExternalOes;
        eye_texture_type_ = GL_TEXTURE_EXTERNAL_OES;
        break;
#endif
      default:
        CARDBOARD_LOGE(
            "The Cardboard SDK does not support the selected texture type on "
            "this platform. Setting GL_TEXTURE_2D as default.");

        fragment_shader = fragment_2d.c_str();
        eye_texture_type_ = GL_TEXTURE_2D;
        break;
    }

    // AVN: The external texture's shader is OpenGL ES 2's and takes no part
    // in the filter.
    program_ = CreateProgram(kDistortionVertexShader, fragment_shader);
    attrib_pos_ = glGetAttribLocation(program_, "a_Position");
    attrib_tex_ = glGetAttribLocation(program_, "a_TexCoords");
    uniform_start_ = glGetUniformLocation(program_, "u_Start");
    uniform_end_ = glGetUniformLocation(program_, "u_End");

    // New uniforms for upscale/sharpen
    uniform_scale_     = glGetUniformLocation(program_, "u_Scale");      // vec2
    uniform_texel_size_= glGetUniformLocation(program_, "u_TexelSize");  // vec2
    uniform_sharpen_   = glGetUniformLocation(program_, "u_Sharpen");    // float

    if (config->single_pass) {
        uniform_texture_array_ = glGetUniformLocation(program_, "u_TextureArray"); // sampler2DArray
        uniform_slice_index_ = glGetUniformLocation(program_, "u_SliceIndex");   // int
    }
    else
    {
        uniform_texture_ = glGetUniformLocation(program_, "u_Texture");
    }

      // Gen buffers, one per eye.
    glGenBuffers(2, &vertices_vbo_[0]);
    glGenBuffers(2, &uvs_vbo_[0]);
    glGenBuffers(2, &elements_vbo_[0]);
    CheckGlError("OpenGlEs3DistortionRendererSetUp");
  }
  //---------------------------------------------------------------------------

  ~OpenGlEs3DistortionRenderer() {
    glDeleteBuffers(2, &vertices_vbo_[0]);
    glDeleteBuffers(2, &uvs_vbo_[0]);
    glDeleteBuffers(2, &elements_vbo_[0]);
    CheckGlError("~OpenGlEs3DistortionRenderer");
  }
    //---------------------------------------------------------------------------

  /*
   * Modifies the OpenGL global state. In particular:
   *   - glGet(GL_ARRAY_BUFFER_BINDING)
   *   - glGet(GL_ELEMENT_ARRAY_BUFFER_BINDING)
   */
  void SetMesh(const CardboardMesh* mesh, CardboardEye eye) override {
    glBindBuffer(GL_ARRAY_BUFFER, vertices_vbo_[eye]);
    glBufferData(
        GL_ARRAY_BUFFER,
        mesh->n_vertices * sizeof(float) * 2,  // Two components per vertex
        mesh->vertices, GL_STATIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, uvs_vbo_[eye]);
    glBufferData(GL_ARRAY_BUFFER,
                 mesh->n_vertices * sizeof(float) * 2,  // Two components per uv
                 mesh->uvs, GL_STATIC_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, elements_vbo_[eye]);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, mesh->n_indices * sizeof(int),
                 mesh->indices, GL_STATIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
    CheckGlError("OpenGlEs3DistortionRenderer::SetMesh");
    elements_count_[eye] = mesh->n_indices;
  }
    //---------------------------------------------------------------------------

  /*
   * Modifies the OpenGL global state. In particular:
   *   - glGet(GL_VIEWPORT)
   *   - glGet(GL_FRAMEBUFFER_BINDING)
   *   - glIsEnabled(GL_SCISSOR_TEST)
   *   - glIsEnabled(GL_CULL_FACE)
   *   - glGet(GL_CLEAR_COLOR_VALUE)
   *   - glGet(GL_CURRENT_PROGRAM)
   *   - glGet(GL_SCISSOR_BOX)
   *   - glGet(GL_ACTIVE_TEXTURE+i)
   *   - glGet(GL_ARRAY_BUFFER_BINDING)
   *   - glGet(GL_ELEMENT_ARRAY_BUFFER_BINDING)
   */
    void RenderEyeToDisplay(
            uint64_t target,
            int x, int y,
            int width, int height,
            const CardboardEyeTextureDescription* left_eye,
            const CardboardEyeTextureDescription* right_eye) override
    {
        if (elements_count_[0] == 0 || elements_count_[1] == 0) {
            CARDBOARD_LOGE("Distortion mesh is empty. SetMesh was not called.");
            return;
        }

        //CARDBOARD_LOGE("SIZE X %d y %d w %d, h %d", x, y, width, height);
        glViewport(x, y, width, height);
        glBindFramebuffer(GL_FRAMEBUFFER, static_cast<GLuint>(target));
        glDisable(GL_SCISSOR_TEST);
        glDisable(GL_CULL_FACE);
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glClear(GL_DEPTH_BUFFER_BIT | GL_COLOR_BUFFER_BIT);

        glUseProgram(program_);

        if (is_single_pass_)
        {
            // Bind the shared texture array once
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D_ARRAY, static_cast<GLuint>(left_eye->texture));
            glUniform1i(uniform_texture_array_, 0);

            // Render left eye (slice 0)
            glDisable(GL_SCISSOR_TEST);
            //glScissor(x, y, width / 2, height);
            glUniform1i(uniform_slice_index_, 0);
            RenderDistortionMesh(left_eye, kLeft);

            // Render right eye (slice 1)
            //glScissor(x + width / 2, y, width / 2, height);
            glUniform1i(uniform_slice_index_, 1);
            RenderDistortionMesh(right_eye, kRight);
        }
        else
        {
            // Left eye
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(left_eye->texture));
            glUniform1i(uniform_texture_, 0);
            RenderDistortionMesh(left_eye, kLeft);

            // Right eye
            glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(right_eye->texture));
            glUniform1i(uniform_texture_, 0);
            RenderDistortionMesh(right_eye, kRight);
        }

        // Cleanup
        glBindBuffer(GL_ARRAY_BUFFER, 0);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
        glDisable(GL_SCISSOR_TEST);
        glFlush(); // Upload & Execute the command buffer!!!!!
        CheckGlError("RenderEyeToDisplay");
    }
    //---------------------------------------------------------------------------

 private:
  /*
   * Modifies the OpenGL global state. In particular:
   *   - glGet(GL_ARRAY_BUFFER_BINDING)
   *   - glGet(GL_ELEMENT_ARRAY_BUFFER_BINDING)
   *   - glGetVertexAttrib(i, GL_VERTEX_ATTRIB_*)
   *   - glGetVertextAttrib(i, GL_VERTEX_ATTRIB_ARRAY_ENABLED)
   *   - glGet(GL_ACTIVE_TEXTURE+i)
   *   - glGet(GL_TEXTURE_BINDING_2D)
   *   - glGetUniform(program, location)
   *   - glGet(GL_ARRAY_BUFFER_BINDING)
   *   - glGet(GL_ELEMENT_ARRAY_BUFFER_BINDING)
   */
  void RenderDistortionMesh(
          const CardboardEyeTextureDescription* eye_description,
          CardboardEye eye) const
  {
      // Bind vertex positions
      glBindBuffer(GL_ARRAY_BUFFER, vertices_vbo_[eye]);
      glVertexAttribPointer(attrib_pos_, 2, GL_FLOAT, false, 0, 0);
      glEnableVertexAttribArray(attrib_pos_);

      // Bind UVs
      glBindBuffer(GL_ARRAY_BUFFER, uvs_vbo_[eye]);
      glVertexAttribPointer(attrib_tex_, 2, GL_FLOAT, false, 0, 0);
      glEnableVertexAttribArray(attrib_tex_);

      glActiveTexture(GL_TEXTURE0);
      if (is_single_pass_)
      {
          // Bind shared texture array and set slice index
          glBindTexture(GL_TEXTURE_2D_ARRAY, static_cast<GLuint>(eye_description->texture));
          glUniform1i(uniform_texture_array_, 0);
          glUniform1i(uniform_slice_index_, (eye == kLeft) ? 0 : 1);
      }
      else
      {
          // Bind 2D texture for this eye
          glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(eye_description->texture));
          glUniform1i(uniform_texture_, 0);
      }

      // Distortion UV remap
      CardboardEyeTextureDescription local = *eye_description;
      local.left_u    = 0.0f;
      local.right_u   = 1.0f;
      local.top_v     = 1.0f;
      local.bottom_v  = 0.0f;

      glUniform2f(uniform_start_, local.left_u, local.bottom_v);
      glUniform2f(uniform_end_,   local.right_u, local.top_v);

      const int small_width = ScaledEyeBufferSize(
          XRRendering::g_full_width, XRRendering::g_eye_internal_scale);
      const int small_height = ScaledEyeBufferSize(
          XRRendering::g_full_height, XRRendering::g_eye_internal_scale);

      // AVN: The part of the texture that holds the eye (see g_texture_width).
      glUniform2f(uniform_scale_,
                  static_cast<float>(small_width) / static_cast<float>(XRRendering::g_texture_width),
                  static_cast<float>(small_height) / static_cast<float>(XRRendering::g_texture_height));

      namespace filter = cardboard::rendering::eye_buffer_filter;
      // One texel of the texture, whatever part of it holds the eye.
      glUniform2f(uniform_texel_size_,
                  1.0f / static_cast<float>(XRRendering::g_texture_width),
                  1.0f / static_cast<float>(XRRendering::g_texture_height));

      glUniform1f(uniform_sharpen_,
                  filter::Strength(XRRendering::g_sharpening_value));

      // Draw mesh
      glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, elements_vbo_[eye]);
      glDrawElements(GL_TRIANGLE_STRIP, elements_count_[eye], GL_UNSIGNED_INT, 0);
      CheckGlError("OpenGlEs3DistortionRenderer::RenderDistortionMesh");
  }
  //---------------------------------------------------------------------------

  std::array<GLuint, 2> vertices_vbo_;  // One per eye.
  std::array<GLuint, 2> uvs_vbo_;
  std::array<GLuint, 2> elements_vbo_;
  std::array<int, 2> elements_count_;

  GLuint program_;
  GLuint attrib_pos_;
  GLuint attrib_tex_;
  GLuint uniform_start_;
  GLuint uniform_end_;

  GLint uniform_scale_;
  GLint uniform_texel_size_;
  GLint uniform_sharpen_;

  // Single Pass
  GLint uniform_texture_array_;
  GLint uniform_slice_index_;

  // Multi Pass
  GLint uniform_texture_;

  GLenum eye_texture_type_;
  bool is_single_pass_ = false;
};

}  // namespace cardboard::rendering

extern "C" {

CardboardDistortionRenderer* CardboardOpenGlEs3DistortionRenderer_create(
    const CardboardOpenGlEsDistortionRendererConfig* config) {
  if (CARDBOARD_IS_NOT_INITIALIZED() || CARDBOARD_IS_ARG_NULL(config)) {
    return nullptr;
  }
  return reinterpret_cast<CardboardDistortionRenderer*>(
      new cardboard::rendering::OpenGlEs3DistortionRenderer(config));
}

}  // extern "C"
