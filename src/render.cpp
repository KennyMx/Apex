// Portable CPU depth rasterizer for the AX-01. All transforms are in metres.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
namespace {
using namespace std;
struct V {
  float x, y, z;
  V operator+(V b) const { return {x + b.x, y + b.y, z + b.z}; }
  V operator-(V b) const { return {x - b.x, y - b.y, z - b.z}; }
  V operator*(float s) const { return {x * s, y * s, z * s}; }
  float dot(V b) const { return x * b.x + y * b.y + z * b.z; }
  V unit() const { return *this * (1 / sqrtf(max(1e-9f, dot(*this)))); }
};
struct Vertex {
  V pix, rgb;
};
void rotate(float &x, float &y, float c, float s) {
  float old = x;
  x = c * x - s * y;
  y = s * old + c * y;
}
float edge(V a, V b, float x, float y) {
  return (b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x);
}
uint8_t channel(float c) { return static_cast<uint8_t>(clamp(c, 0.f, 255.f)); }
void raster(Vertex a, Vertex b, Vertex c, uint8_t *rgba, float *depth, int w,
            int h) {
  V x = a.pix, y = b.pix, z = c.pix;
  if (min({x.z, y.z, z.z}) < .1f)
    return;
  float area = edge(x, y, z.x, z.y);
  if (abs(area) < .001f)
    return;
  int x0 = max(0, int(floor(min({x.x, y.x, z.x})))),
      x1 = min(w - 1, int(ceil(max({x.x, y.x, z.x}))));
  int y0 = max(0, int(floor(min({x.y, y.y, z.y})))),
      y1 = min(h - 1, int(ceil(max({x.y, y.y, z.y}))));
  float inv = 1 / area;
  for (int j = y0; j <= y1; j++)
    for (int i = x0; i <= x1; i++) {
      float u = edge(y, z, i + .5f, j + .5f) * inv,
            v = edge(z, x, i + .5f, j + .5f) * inv, t = 1 - u - v;
      if (min({u, v, t}) < -.00001f)
        continue;
      int k = j * w + i;
      float d = u * x.z + v * y.z + t * z.z;
      if (d >= depth[k])
        continue;
      depth[k] = d;
      V color = a.rgb * u + b.rgb * v + c.rgb * t;
      rgba[k * 4] = channel(color.x);
      rgba[k * 4 + 1] = channel(color.y);
      rgba[k * 4 + 2] = channel(color.z);
      rgba[k * 4 + 3] = 255;
    }
}
} // namespace
extern "C" void draw_car(const int16_t *xyz, const int8_t *normals,
                         const uint8_t *parts, const uint16_t *indices,
                         const uint8_t *palette, int nv, int nf,
                         const float *params, uint8_t *image, float *depth,
                         int w, int h) {
  // camera basis rows and origin, focal length and optical centre, spin, steer,
  // DRS
  V right{params[0], params[1], params[2]},
      down{params[3], params[4], params[5]},
      forward{params[6], params[7], params[8]},
      camera{params[9], params[10], params[11]};
  float cf = cosf(params[15]), sf = sinf(params[15]), cs = cosf(params[16]),
        ss = sinf(params[16]), cd = cosf(.93f * params[17]),
        sd = sinf(.93f * params[17]);
  thread_local std::vector<Vertex> vertices;
  vertices.resize(nv);
  V light = V{.45f, -.55f, .86f}.unit();
  for (int i = 0; i < nv; i++) {
    V p = V{float(xyz[3 * i]), float(xyz[3 * i + 1]), float(xyz[3 * i + 2])} *
          .0001f;
    V n = V{float(normals[3 * i]), float(normals[3 * i + 1]),
            float(normals[3 * i + 2])} *
          (1.f / 127.f);
    int mat = parts[2 * i], joint = parts[2 * i + 1];
    if (joint > 0 && joint < 5) {
      V hub{joint < 3 ? 1.93f : -1.62f,
            (joint % 2 ? -1.f : 1.f) * (joint < 3 ? .803f : .758f), .36f};
      p = p - hub;
      rotate(p.z, p.x, cf, sf);
      rotate(n.z, n.x, cf, sf);
      if (joint < 3) {
        rotate(p.x, p.y, cs, ss);
        rotate(n.x, n.y, cs, ss);
      }
      p = p + hub;
    } else if (joint == 5) {
      V pivot{-2.207f, 0, .998f};
      p = p - pivot;
      rotate(p.x, p.z, cd, sd);
      rotate(n.x, n.z, cd, sd);
      p = p + pivot;
    }
    V d = p - camera, eye = (camera - p).unit();
    float scale = params[12] / max(.1f, d.dot(forward));
    V pixel{params[13] + scale * d.dot(right), params[14] + scale * d.dot(down),
            d.dot(forward)};
    if (n.dot(eye) < 0)
      n = n * (-1);
    auto color = palette + 3 * mat;
    V base{float(color[0]), float(color[1]), float(color[2])};
    float shiny = mat == 2 ? .17f : mat == 8 ? .04f : mat == 3 ? 1.f : .74f;
    float ambient = .57f + .23f * n.z + .37f * max(0.f, n.dot(light));
    float shine =
        powf(max(0.f, n.dot((light + eye).unit())), mat == 2 ? 10.f : 55.f);
    float rim = powf(max(0.f, 1.f - n.dot(eye)), 3.f);
    V reflection = n * (2 * n.dot(eye)) - eye;
    float panel = max(0.f, 1.f - abs(reflection.z - .52f) * 7);
    V rgb =
        base * ambient +
        V{.88f, .94f, 1.f} * (shiny * (125 * shine + 80 * rim + 65 * panel));
    vertices[i] = {pixel, rgb};
  }
  for (int i = 0; i < nf; i++) {
    auto idx = indices + 3 * i;
    raster(vertices[idx[0]], vertices[idx[1]], vertices[idx[2]], image, depth,
           w, h);
  }
}
