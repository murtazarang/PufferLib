#include "drive.h"
#define Env Drive
#define MY_GET
#include "../env_binding.h"

static PyObject* my_get(PyObject* dict, Env* env) {
    PyObject* num_agents = PyLong_FromLong(env->active_agent_count);
    PyObject* rng = PyLong_FromUnsignedLong(env->rng);
    PyDict_SetItemString(dict, "num_agents", num_agents);
    PyDict_SetItemString(dict, "rng", rng);
    Py_DECREF(num_agents);
    Py_DECREF(rng);
    return dict;
}

static int my_init(Env* env, PyObject* args, PyObject* kwargs) {
    env->human_agent_idx = unpack(kwargs, "human_agent_idx");
    env->reward_vehicle_collision = unpack(kwargs, "reward_vehicle_collision");
    env->reward_offroad_collision = unpack(kwargs, "reward_offroad_collision");
    env->reward_goal_post_respawn = unpack(kwargs, "reward_goal_post_respawn");
    env->reward_vehicle_collision_post_respawn = unpack(kwargs, "reward_vehicle_collision_post_respawn");
    env->spawn_immunity_timer = unpack(kwargs, "spawn_immunity_timer");
    env->max_episode_steps = unpack(kwargs, "max_episode_steps");
    env->num_agents = unpack(kwargs, "max_agents");
    int num_maps = unpack(kwargs, "num_maps");

    // A few maps have no car to control
    while(env->active_agent_count == 0){
        if(env->entities != NULL){
            c_close(env);
        }
        sprintf(env->map_name, "resources/drive/binaries/map_%03d.bin", rand_r(&env->rng) % num_maps);
        init(env);
    }
    return 0;
}

static int my_log(PyObject* dict, Log* log) {
    assign_to_dict(dict, "perf", log->perf);
    assign_to_dict(dict, "score", log->score);
    assign_to_dict(dict, "episode_return", log->episode_return);
    assign_to_dict(dict, "episode_length", log->episode_length);
    assign_to_dict(dict, "offroad_rate", log->offroad_rate);
    assign_to_dict(dict, "collision_rate", log->collision_rate);
    assign_to_dict(dict, "dnf_rate", log->dnf_rate);
    assign_to_dict(dict, "n", log->n);
    assign_to_dict(dict, "completion_rate", log->completion_rate);
    assign_to_dict(dict, "clean_collision_rate", log->clean_collision_rate);
    return 0;
}
