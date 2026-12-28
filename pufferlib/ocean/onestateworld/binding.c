#include "onestateworld.h"

#define Env World
#define MY_SEED
#include "../env_binding.h"

static void my_seed(Env* env, uint64_t seed) {
    env->rng = seed;
    env->hasSpare = 0;
}

static int my_init(Env* env, PyObject* args, PyObject* kwargs) {
    env->mean_left = unpack(kwargs, "mean_left");
    env->mean_right = unpack(kwargs, "mean_right");
    env->var_right = unpack(kwargs, "var_right");
    env->max_episode_steps = unpack(kwargs, "max_episode_steps");
    return 0;
}

static int my_log(PyObject* dict, Log* log) {
    assign_to_dict(dict, "perf", log->perf);
    assign_to_dict(dict, "score", log->score);
    assign_to_dict(dict, "episode_return", log->episode_return);
    assign_to_dict(dict, "episode_length", log->episode_length);
    return 0;
}
