// A number of the Python code with its numpy type: a Python float (a double), or a numpy
// float32. numpy (2.x, NEP 50) treats Python numbers as "weak": an operation between a Python
// number and a float32 is done in float32, the Python number being rounded to float32 first;
// between two Python floats, in double. The search's statistics mix both (the network's
// values are float32, the rewards Python floats), and the engine must round where Python does.
#pragma once

namespace pacman {

struct PyFloat {
    double v = 0.;
    bool f32 = false;      // a numpy float32 (v holds a float exactly)

    static PyFloat py(double x) { return {x, false}; }
    static PyFloat np32(float x) { return {static_cast<double>(x), true}; }
    double value() const { return v; }
};

inline PyFloat operator+(PyFloat a, PyFloat b) {
    if (a.f32 || b.f32) return PyFloat::np32(static_cast<float>(a.v) + static_cast<float>(b.v));
    return PyFloat::py(a.v + b.v);
}
inline PyFloat operator-(PyFloat a, PyFloat b) {
    if (a.f32 || b.f32) return PyFloat::np32(static_cast<float>(a.v) - static_cast<float>(b.v));
    return PyFloat::py(a.v - b.v);
}
inline PyFloat operator*(PyFloat a, PyFloat b) {
    if (a.f32 || b.f32) return PyFloat::np32(static_cast<float>(a.v) * static_cast<float>(b.v));
    return PyFloat::py(a.v * b.v);
}
inline PyFloat operator/(PyFloat a, PyFloat b) {
    if (a.f32 || b.f32) return PyFloat::np32(static_cast<float>(a.v) / static_cast<float>(b.v));
    return PyFloat::py(a.v / b.v);
}
// Comparisons too are made in float32 when one side is a float32 (np.float32(1) == 1 + 1e-10).
inline bool operator>(PyFloat a, PyFloat b) {
    if (a.f32 || b.f32) return static_cast<float>(a.v) > static_cast<float>(b.v);
    return a.v > b.v;
}
inline bool operator<(PyFloat a, PyFloat b) { return b > a; }
inline bool operator==(PyFloat a, PyFloat b) {
    if (a.f32 || b.f32) return static_cast<float>(a.v) == static_cast<float>(b.v);
    return a.v == b.v;
}

}  // namespace pacman
