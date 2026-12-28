#include "terraform.h"

#define Env Terraform
#define MY_SEED
#include "../env_binding.h"

static void my_seed(Env* env, uint64_t seed) {
    env->rng = seed;
    if (env->orig_map) {
        make_map(env);
    }
}

static int my_init(Env* env, PyObject* args, PyObject* kwargs) {
    env->size = unpack(kwargs, "size");
    env->num_agents = unpack(kwargs, "num_agents");
    env->reward_scale = unpack(kwargs, "reward_scale");
    env->max_episode_steps = unpack(kwargs, "max_episode_steps");
    init(env);
    return 0;
}

static int my_log(PyObject* dict, Log* log) {
    assign_to_dict(dict, "perf", log->perf);
    assign_to_dict(dict, "score", log->score);
    assign_to_dict(dict, "episode_return", log->episode_return);
    assign_to_dict(dict, "episode_length", log->episode_length);
    assign_to_dict(dict, "quadrant_progress", log->quadrant_progress);
    return 0;
}
