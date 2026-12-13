#include <algorithm>
#include <cmath>
#include <vector>
using namespace std;
struct Vec {
  double x, y;
  Vec operator+(Vec b) const { return {x + b.x, y + b.y}; }
  Vec operator-(Vec b) const { return {x - b.x, y - b.y}; }
  Vec operator*(double s) const { return {x * s, y * s}; }
  double dot(Vec b) const { return x * b.x + y * b.y; }
  double cross(Vec b) const { return x * b.y - y * b.x; }
  double norm() const { return hypot(x, y); }
  Vec left() const { return {-y, x}; }
};
Vec unit(double a) { return {cos(a), sin(a)}; }
struct Track {
  vector<Vec> p;
  struct Segment {
    Vec a, d;
  };
  vector<Segment> walls;
  vector<double> wx, wy;
  double ds;
  int wrap(int i) const {
    int n = p.size();
    return (i % n + n) % n;
  }
  Vec at(int i) const { return p[wrap(i)]; }
  Vec tangent(int i) const {
    auto v = at(i + 1) - at(i - 1);
    return v * (1 / v.norm());
  }
  Track(const double *xy, int n, double step) : ds(step) {
    for (int i = 0; i < n; i++)
      p.push_back({xy[4 * i], xy[4 * i + 1]});
    for (int side : {2, 3})
      for (int i = 0; i < n; i++) {
        auto edge = [&](int j) {
          return at(j) + tangent(j).left() *
                             (xy[4 * wrap(j) + side] * (side == 2 ? -1 : 1));
        };
        Vec a = edge(i), b = edge(i + 1);
        wx.push_back(a.x);
        wy.push_back(a.y);
        walls.push_back({a, b - a});
      }
  }
};
extern "C" Track *create(const double *xy, int n, double ds) {
  return new Track(xy, n, ds);
}
extern "C" void destroy(Track *t) { delete t; }
// State: x,y,heading,speed,steering,unwrapped nearest index,progress,lateral
// offset,yaw rate.
extern "C" void sense(Track *t, double *s, float *obs) {
  Vec pos{s[0], s[1]}, rays[19];
  for (int j = 0; j < 19; j++) {
    rays[j] = unit(s[2] + (j - 9) * M_PI / 18);
    obs[j] = 1;
  }
  // SIMD broad phase. Batch contiguous coordinates, then intersect only nearby
  // walls.
  constexpr int batch = 64;
  alignas(64) double distance2[batch];
  for (int base = 0; base < (int)t->walls.size(); base += batch) {
    int count = min(batch, (int)t->walls.size() - base);
#ifdef APEX_SIMD
#pragma omp simd
#endif
    for (int i = 0; i < count; i++) {
      double dx = t->wx[base + i] - pos.x, dy = t->wy[base + i] - pos.y;
      distance2[i] = dx * dx + dy * dy;
    }
    for (int i = 0; i < count; i++) {
      if (distance2[i] > 94 * 94)
        continue;
      auto &wall = t->walls[base + i];
      Vec a = wall.a - pos;

      for (int j = 0; j < 19; j++) {
        double d = rays[j].cross(wall.d);
        if (abs(d) < 1e-10)
          continue;
        double u = a.cross(rays[j]) / d;
        if (u < 0 || u > 1)
          continue;
        double r = a.cross(wall.d) / d;
        if (r >= 0 && r < 90 * obs[j])
          obs[j] = r / 90;
      }
    }
  }
  obs[19] = s[3] / 50;
  obs[20] = s[4] / .48;
  obs[21] = s[8] / 2;
}
// Dynamic bicycle with axle slip, load transfer, load-sensitive grip and a
// friction circle. SI units. State 9..14: lateral velocity, ax, ay, gear,
// remaining shift interruption, aerodynamic load.
extern "C" void advance(Track *t, double *s, double steer, double pedal,
                        const double *setup, double grade, bool drs,
                        int count) {
  const double mass = setup[0], mu = setup[1], power = setup[2], cl = setup[3],
               cd = setup[4];
  constexpr double dt = .005, wheelbase = 3.55, a = 1.93, b = wheelbase - a,
                   g = 9.81;
  double &u = s[3], &v = s[9], &yaw = s[8];
  for (int j = 0; j < count; j++) {
    s[4] += clamp(steer * .48 - s[4], -2.4 * dt, 2.4 * dt);
    const double dynamicPressure = .6 * u * u;
    s[14] = dynamicPressure * cl * (drs ? .86 : 1.);
    const double resistance = dynamicPressure * cd * (drs ? .8 : 1.) +
                              .014 * mass * g + grade * mass * g;
    const double total = mass * g + s[14];
    const double front =
        clamp(mass * (g * b - .29 * s[10]) / wheelbase + .427 * s[14],
              .22 * total, .75 * total);
    const double rear = total - front;
    auto capacity = [&](double load) {
      return mu * load * pow(load / (mass * g * .5), -.09);
    };
    const double cf = capacity(front), cr = capacity(rear);
    const double slipF = s[4] - atan2(v + a * yaw, max(5., u));
    const double slipR = -atan2(v - b * yaw, max(5., u));
    const double fyF = cf * tanh(19 * slipF), fyR = cr * tanh(24 * slipR);
    const double availableF = sqrt(max(0., cf * cf - fyF * fyF)),
                 availableR = sqrt(max(0., cr * cr - fyR * fyR));
    constexpr double shifts[] = {0, 31, 41, 51, 60, 69, 79, 88, 110};
    int gear = clamp(int(s[12]), 1, 8);
    if (s[13] <= 0) {
      if (gear < 8 && u > shifts[gear]) {
        gear++;
        s[13] = .025;
      } else if (gear > 1 && u < shifts[gear - 1] - 3) {
        gear--;
        s[13] = .035;
      }
    }
    s[12] = gear;
    double drive = power / max(u, 12.) * (s[13] > 0 ? .25 : 1.);
    s[13] = max(0., s[13] - dt);
    const double fxF = min(0., pedal) * availableF;
    const double fxR =
        pedal >= 0 ? min(availableR, drive * pedal) : pedal * availableR;
    const double fy = fyF * cos(s[4]) + fxF * sin(s[4]);
    s[10] = (fxR + fxF * cos(s[4]) - fyF * sin(s[4]) - resistance) / mass;
    s[11] = (fy + fyR) / mass;
    double du = s[10] + yaw * v, dv = s[11] - yaw * u;
    yaw += dt * (a * fy - b * fyR) / (mass * 1.86);
    u = max(0., u + dt * du);
    v += dt * dv;
    s[2] += dt * yaw;
    s[0] += dt * (u * cos(s[2]) - v * sin(s[2]));
    s[1] += dt * (u * sin(s[2]) + v * cos(s[2]));
  }
  Vec pos{s[0], s[1]};
  int k = s[5];
  double best = 1e9;
  for (int i = k - 4; i <= k + 4; i++) {
    Vec d = pos - t->at(i);
    if (d.dot(d) < best) {
      best = d.dot(d);
      s[5] = i;
    }
  }
  Vec tangent = t->tangent(s[5]), d = pos - t->at(s[5]);
  s[6] = s[5] * t->ds + d.dot(tangent);
  s[7] = tangent.cross(d);
}
