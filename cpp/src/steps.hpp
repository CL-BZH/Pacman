// Steps<T>: a computation that stops each time it needs the network, as the Python generators
// of pacman_mcts.py (search_steps) and pacman_play.py (play_game_steps), written as a C++20
// coroutine. Inside it:
//     const Answer& a = co_await Ask{n, states};   // n positions for the network
//     U u = co_await other_steps(...);              // runs another Steps to its end (yield from)
//     co_return value;
// A driver (run_lanes in play.cpp) starts it with advance(), finds its request with
// asking(), writes the answer there and calls advance() again, until done().
//
// A Steps that awaits another one hands over to it: advance() always resumes the innermost
// coroutine of the chain, and when that one ends, resumes its parent.
#pragma once
#include <coroutine>
#include <exception>
#include <optional>
#include <utility>
#include <vector>

namespace pacman {

// A request: the network's outputs for n positions (n * state size floats, one after the other),
// or, for a 'policy' request (one position), the agent's move, greedy or sampled.
struct Ask {
    int n = 0;
    std::vector<float> states;
    bool policy = false;
    bool stochastic = false;
    bool leaf = false;      // the ends of rollouts: their values count (Network::Judge)
};

// The answer: probabilities (softmax of the logits, n * actions floats) and values (n, in game
// units: the network's value divided by the reward scale); for a policy request, the move.
struct Answer {
    std::vector<float> probs;
    std::vector<float> values;
    int move = -1;
};

// What every coroutine frame of a chain has, whatever its result type.
struct StepsFrame {
    Ask request;
    Answer answer;
    bool asking = false;
    StepsFrame* child = nullptr;       // the coroutine it awaits, if any
    StepsFrame* parent = nullptr;
    std::coroutine_handle<> self;
    std::exception_ptr error;
};

template <class T>
class Steps {
public:
    struct promise_type : StepsFrame {
        std::optional<T> value;

        Steps get_return_object() {
            auto h = std::coroutine_handle<promise_type>::from_promise(*this);
            this->self = h;
            return Steps(h);
        }
        std::suspend_always initial_suspend() noexcept { return {}; }
        std::suspend_always final_suspend() noexcept { return {}; }
        void return_value(T v) { value = std::move(v); }
        void unhandled_exception() { this->error = std::current_exception(); }

        // co_await Ask{...}: stop until the driver has written the answer
        auto await_transform(Ask ask) {
            this->request = std::move(ask);
            this->asking = true;
            struct Awaiter {
                promise_type* p;
                bool await_ready() const noexcept { return false; }
                void await_suspend(std::coroutine_handle<>) const noexcept {}
                const Answer& await_resume() const noexcept { return p->answer; }
            };
            return Awaiter{this};
        }

        // co_await steps: the driver runs 'steps' (and what it awaits) to its end first. A
        // temporary lives until the end of the full expression, after the suspension.
        template <class U>
        auto await_transform(Steps<U>&& other) {
            this->child = other.frame();
            other.frame()->parent = this;
            struct Awaiter {
                Steps<U>* s;
                bool await_ready() const noexcept { return false; }
                void await_suspend(std::coroutine_handle<>) const noexcept {}
                U await_resume() const { return s->take(); }
            };
            return Awaiter{&other};
        }
    };

    using handle = std::coroutine_handle<promise_type>;

    Steps() = default;
    explicit Steps(handle h) : h_(h) {}
    Steps(Steps&& o) noexcept : h_(std::exchange(o.h_, {})) {}
    Steps& operator=(Steps&& o) noexcept {
        if (this != &o) {
            if (h_) h_.destroy();
            h_ = std::exchange(o.h_, {});
        }
        return *this;
    }
    Steps(const Steps&) = delete;
    Steps& operator=(const Steps&) = delete;
    ~Steps() {
        if (h_) h_.destroy();
    }

    explicit operator bool() const { return static_cast<bool>(h_); }
    StepsFrame* frame() { return &h_.promise(); }
    bool done() const { return h_.done(); }
    T take() {
        if (h_.promise().error) std::rethrow_exception(h_.promise().error);
        return std::move(*h_.promise().value);
    }

    // The innermost coroutine of the chain: the one whose request is pending.
    StepsFrame* asking() {
        StepsFrame* f = frame();
        while (f->child) f = f->child;
        return f;
    }

    // Resume the chain (the answer to the pending request, if any, written in asking()->answer)
    // until it asks something or the outermost coroutine ends.
    void advance() {
        StepsFrame* f = asking();
        f->asking = false;
        while (true) {
            f->self.resume();
            if (f->asking) return;                     // a request for the network
            if (f->child) {                            // it awaits another coroutine
                f = f->child;
                continue;
            }
            // It has ended (or failed): its parent takes the result (or the exception)
            StepsFrame* p = f->parent;
            if (!p) {
                if (f->error) std::rethrow_exception(f->error);
                return;
            }
            p->child = nullptr;
            f = p;
        }
    }

private:
    handle h_;
};

}  // namespace pacman
