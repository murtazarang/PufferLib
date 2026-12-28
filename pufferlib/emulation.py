from pdb import set_trace as T

import numpy as np
import warnings

import gymnasium
import inspect

import pufferlib
import pufferlib.spaces
from pufferlib.spaces import Discrete, MultiBinary, MultiDiscrete, Tuple, Dict

def emulate(struct, sample):
    if isinstance(sample, dict):
        for k, v in sample.items():
            emulate(struct[k], v)
    elif isinstance(sample, tuple):
        for i, v in enumerate(sample):
            emulate(struct[f'f{i}'], v)
    else:
        struct[()] = sample

def make_buffer(arr_dtype, struct_dtype, struct, n=None):
    '''None instead of 1 makes it work for 1 agent PZ envs'''
    '''
    if n is None:
        struct = np.zeros(1, dtype=struct_dtype)
    else:
        struct = np.zeros(n, dtype=struct_dtype)
    '''

    arr = struct.view(arr_dtype)

    if n is None:
        arr = arr.ravel()
    else:
        arr = arr.reshape(n, -1)

    return arr

def _nativize(struct, space):
    if isinstance(space, Discrete):
        return struct.item()
    elif isinstance(space, Tuple):
        return tuple(_nativize(struct[f'f{i}'], elem)
            for i, elem in enumerate(space))
    elif isinstance(space, Dict):
        return {k: _nativize(struct[k], value)
            for k, value in space.items()}
    else:
        return struct

def nativize(arr, space, struct_dtype):
    arr = np.asarray(arr).ravel()
    if isinstance(space, (MultiBinary, MultiDiscrete)):
        return arr

    return _nativize(arr.view(struct_dtype)[0], space)

# TODO: Uncomment?
'''
try:
    from pufferlib.extensions import emulate, nativize
except ImportError:
    warnings.warn('PufferLib Cython extensions not installed. Using slow Python versions')
'''

def get_dtype_bounds(dtype):
    if dtype == bool:
        return 0, 1
    elif np.issubdtype(dtype, np.integer):
        return np.iinfo(dtype).min, np.iinfo(dtype).max
    elif np.issubdtype(dtype, np.unsignedinteger):
        return np.iinfo(dtype).min, np.iinfo(dtype).max
    elif np.issubdtype(dtype, np.floating):
        # Gym fails on float64
        return np.finfo(np.float32).min, np.finfo(np.float32).max
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")


def dtype_from_space(space, binary=None):
    if isinstance(space, pufferlib.spaces.Tuple):
        dtype = []
        for i, elem in enumerate(space):
            dtype.append((f'f{i}', dtype_from_space(elem, binary)))
    elif isinstance(space, pufferlib.spaces.Dict):
        dtype = []
        for k, value in space.items():
            dtype.append((k, dtype_from_space(value, binary)))
    elif isinstance(space, (pufferlib.spaces.Discrete)):
        dtype = (np.int32, ())
    elif isinstance(space, (pufferlib.spaces.MultiDiscrete)):
        dtype = (np.int32, space.shape)
    elif binary and isinstance(space, pufferlib.spaces.MultiBinary):
        dtype = (binary, space.shape)
    else:
        dtype = (space.dtype, space.shape)

    return np.dtype(dtype, align=True)

def flatten_space(space):
    if isinstance(space, pufferlib.spaces.Tuple):
        subspaces = []
        for e in space:
            subspaces.extend(flatten_space(e))
        return subspaces
    elif isinstance(space, pufferlib.spaces.Dict):
        subspaces = []
        for e in space.values():
            subspaces.extend(flatten_space(e))
        return subspaces
    else:
        return [space]

def emulate_observation_space(space):
    emulated_dtype = dtype_from_space(space)

    if isinstance(space, pufferlib.spaces.Box):
        return space, emulated_dtype

    leaves = flatten_space(space)
    dtypes = [dtype_from_space(e).base for e in leaves]
    if dtypes.count(dtypes[0]) == len(dtypes):
        dtype = dtypes[0]
    else:
        dtype = np.dtype(np.uint8)

    mmin, mmax = get_dtype_bounds(dtype)
    numel = emulated_dtype.itemsize // dtype.itemsize
    emulated_space = gymnasium.spaces.Box(low=mmin, high=mmax, shape=(numel,), dtype=dtype)
    return emulated_space, emulated_dtype

def emulate_action_space(space):
    if isinstance(space, pufferlib.spaces.Box):
        return space, space.dtype
    elif isinstance(space, (pufferlib.spaces.Discrete, pufferlib.spaces.MultiDiscrete)):
        return space, np.int32

    emulated_dtype = dtype_from_space(space, binary=np.int32)
    sizes = []
    for e in flatten_space(space):
        if isinstance(e, pufferlib.spaces.MultiDiscrete):
            sizes.extend(e.nvec)
        elif isinstance(e, pufferlib.spaces.MultiBinary):
            sizes.extend([2] * e.n)
        else:
            sizes.append(e.n)

    emulated_space = gymnasium.spaces.MultiDiscrete(sizes)
    return emulated_space, emulated_dtype

def space_layout(space):
    '''Return what sets the buffer layout of a space. Box bounds do not count.'''
    if isinstance(space, pufferlib.spaces.Box):
        return space.shape, space.dtype
    return space

def pad_box_spaces(spaces):
    '''Return one flat Box that holds every Box in spaces. Pad short ones with zeros.'''
    dtype = spaces[0].dtype
    if any(s.dtype != dtype for s in spaces):
        raise pufferlib.APIUsageError(f'Cannot pad Box spaces with different dtypes: {spaces}')

    n = max(s.low.size for s in spaces)
    low = np.minimum.reduce([np.pad(s.low.ravel(), (0, n - s.low.size)) for s in spaces])
    high = np.maximum.reduce([np.pad(s.high.ravel(), (0, n - s.high.size)) for s in spaces])
    return gymnasium.spaces.Box(low=low, high=high, dtype=dtype)

def pad_action_spaces(spaces):
    '''Return one action space for all agents and the number of actions each agent uses.

    Discrete: Discrete(max n). Box: one flat Box of the largest size.
    '''
    if all(isinstance(s, pufferlib.spaces.Discrete) for s in spaces):
        sizes = [int(s.n) for s in spaces]
        return pufferlib.spaces.Discrete(max(sizes)), sizes
    if all(isinstance(s, pufferlib.spaces.Box) for s in spaces):
        return pad_box_spaces(spaces), [s.low.size for s in spaces]
    raise pufferlib.APIUsageError(
        f'Cannot pad action spaces that are not all Discrete or all Box: {spaces}')


class GymnasiumPufferEnv(gymnasium.Env):
    def __init__(self, env=None, env_creator=None, env_args=[], env_kwargs={}, buf=None, seed=0):
        self.env = make_object(env, env_creator, env_args, env_kwargs)

        self.initialized = False
        self.done = True

        self.is_observation_checked = False
        self.is_action_checked = False

        self.observation_space, self.obs_dtype = emulate_observation_space(
            self.env.observation_space)
        self.action_space, self.atn_dtype = emulate_action_space(
            self.env.action_space)
        self.single_observation_space = self.observation_space
        self.single_action_space = self.action_space
        self.num_agents = 1

        self.is_obs_emulated = self.single_observation_space is not self.env.observation_space
        self.is_atn_emulated = self.single_action_space is not self.env.action_space
        self.emulated = dict(
            observation_dtype=self.observation_space.dtype,
            emulated_observation_dtype=self.obs_dtype,
        )

        self.render_modes = 'human rgb_array'.split()

        pufferlib.set_buffers(self, buf)
        if isinstance(self.env.observation_space, (pufferlib.spaces.Box, MultiBinary, MultiDiscrete)):
            self.obs_struct = self.observations.reshape(1, *self.env.observation_space.shape)
        else:
            self.obs_struct = self.observations.view(self.obs_dtype)
 
    @property
    def render_mode(self):
        return self.env.render_mode

    def seed(self, seed):
        self.env.seed(seed)

    def reset(self, seed=None):
        self.initialized = True
        self.done = False

        ob, info = _seed_and_reset(self.env, seed)
        if not self.is_observation_checked:
            self.is_observation_checked = check_space(
                ob, self.env.observation_space)

        if self.is_obs_emulated:
            emulate(self.obs_struct, ob)
        else:
            self.observations[:] = ob

        self.rewards[0] = 0
        self.terminals[0] = False
        self.truncations[0] = False
        self.masks[0] = True
 
        return self.observations, info
 
    def step(self, action):
        '''Execute an action and return (observation, reward, done, info)'''
        if not self.initialized:
            raise pufferlib.APIUsageError('step() called before reset()')
        if self.done:
            raise pufferlib.APIUsageError('step() called after environment is done')

        # Unpack actions from multidiscrete into the original action space
        if self.is_atn_emulated:
            action = nativize(action, self.env.action_space, self.atn_dtype)
        elif isinstance(action, np.ndarray):
            action = action.ravel()
            # TODO: profile or speed up
            if isinstance(self.action_space, pufferlib.spaces.Discrete):
                action = action[0]

        if not self.is_action_checked:
            self.is_action_checked = check_space(
                action, self.env.action_space)

        ob, reward, done, truncated, info = self.env.step(action)

        if self.is_obs_emulated:
            emulate(self.obs_struct, ob)
        else:
            self.observations[:] = ob

        if done or truncated:
            if self.final_observations is not None:
                self.final_observations[:] = self.observations

            ob, _ = self.env.reset()
            if self.is_obs_emulated:
                emulate(self.obs_struct, ob)
            else:
                self.observations[:] = ob

        self.rewards[0] = reward
        self.terminals[0] = done
        self.truncations[0] = truncated and not done
        self.masks[0] = True
        return self.observations, reward, done, truncated, info

    def render(self):
        return self.env.render()

    def close(self):
        return self.env.close()

class PettingZooPufferEnv:
    def __init__(self, env=None, env_creator=None, env_args=[], env_kwargs={}, buf=None, seed=0):
        self.env = make_object(env, env_creator, env_args, env_kwargs)
        self.initialized = False

        self.is_observation_checked = False
        self.is_action_checked = False

        # Compute the observation and action spaces
        single_agent = self.possible_agents[0]
        self.env_single_observation_space = self.env.observation_space(single_agent)
        self.env_single_action_space = self.env.action_space(single_agent)
        self.single_observation_space, self.obs_dtype = (
            emulate_observation_space(self.env_single_observation_space))
        self.single_action_space, self.atn_dtype = (
            emulate_action_space(self.env_single_action_space))
        self.is_obs_emulated = self.single_observation_space is not self.env_single_observation_space
        self.is_atn_emulated = self.single_action_space is not self.env_single_action_space

        # If the agents have different spaces, pad them into one shared space.
        # If their action spaces differ, also add an action mask to each observation.
        obs_spaces = [self.env.observation_space(a) for a in self.possible_agents]
        atn_spaces = [self.env.action_space(a) for a in self.possible_agents]
        self.is_obs_padded = any(space_layout(s) != space_layout(obs_spaces[0]) for s in obs_spaces)
        self.is_atn_padded = any(space_layout(s) != space_layout(atn_spaces[0]) for s in atn_spaces)
        self.box_action_spaces = {}
        if self.is_obs_padded or self.is_atn_padded:
            obs_space = pad_box_spaces([emulate_observation_space(s)[0] for s in obs_spaces])
            if self.is_atn_padded:
                self.single_action_space, sizes = pad_action_spaces(atn_spaces)
                self.is_atn_emulated = False
                self.action_masks = (np.arange(max(sizes)) < np.array(sizes)[:, None]).astype(np.int8)
                obs_space = gymnasium.spaces.Dict({
                    'action_mask': gymnasium.spaces.Box(0, 1, (max(sizes),), np.int8),
                    'observation': obs_space,
                })
                if isinstance(self.single_action_space, pufferlib.spaces.Box):
                    self.box_action_spaces = dict(zip(self.possible_agents, atn_spaces))
            self.single_observation_space, self.obs_dtype = emulate_observation_space(obs_space)
            self.is_obs_emulated = True

        self.emulated = dict(
            observation_dtype = self.single_observation_space.dtype,
            emulated_observation_dtype = self.obs_dtype,
        )

        self.num_agents = len(self.possible_agents)

        pufferlib.set_buffers(self, buf)
        if self.is_obs_padded or self.is_atn_padded:
            # Agent i writes its own flat observation into the front of row i
            rows = self.observations
            if self.is_atn_padded:
                struct = self.observations.view(self.obs_dtype)[:, 0]
                rows, self.obs_masks = struct['observation'], struct['action_mask']
            self.obs_struct = []
            for row, space in zip(rows, obs_spaces):
                emulated, dtype = emulate_observation_space(space)
                row = row[:emulated.low.size]
                self.obs_struct.append(row.view(dtype) if dtype.names else row.reshape(space.shape))
        elif isinstance(self.env_single_observation_space, (pufferlib.spaces.Box, MultiBinary, MultiDiscrete)):
            self.obs_struct = self.observations.reshape(self.num_agents, *self.env_single_observation_space.shape)
        else:
            self.obs_struct = self.observations.view(self.obs_dtype)

    @property
    def render_mode(self):
        return self.env.render_mode

    @property
    def agents(self):
        return self.env.agents

    @property
    def possible_agents(self):
        return self.env.possible_agents

    @property
    def done(self):
        return len(self.agents) == 0

    def observation_space(self, agent):
        '''Returns the observation space for a single agent'''
        if agent not in self.possible_agents:
            raise pufferlib.InvalidAgentError(agent, self.possible_agents)

        return self.single_observation_space

    def action_space(self, agent):
        '''Returns the action space for a single agent'''
        if agent not in self.possible_agents:
            raise pufferlib.InvalidAgentError(agent, self.possible_agents)

        return self.single_action_space

    def write_row(self, i, obs):
        agent = self.possible_agents[i]
        if agent not in obs or agent in self.ended:
            self.observations[i] = 0
            return

        if self.is_obs_emulated:
            emulate(self.obs_struct[i], obs[agent])
        else:
            self.observations[i] = obs[agent]
        if self.is_atn_padded:
            self.obs_masks[i] = self.action_masks[i]

    def reset(self, seed=None):
        if not self.initialized:
            self.dict_obs = {agent: self.observations[i] for i, agent in enumerate(self.possible_agents)}

        self.initialized = True

        obs, info = self.env.reset(seed=seed)
        self.ended = set()
        self.in_row = set(obs)

        if not self.is_observation_checked:
            for k, ob in obs.items():
                self.is_observation_checked = check_space(
                    ob, self.env.observation_space(k))

        for i in range(self.num_agents):
            self.write_row(i, obs)

        self.rewards[:] = 0
        self.terminals[:] = False
        self.truncations[:] = False
        self.masks[:] = [agent in obs for agent in self.possible_agents]
        return self.dict_obs, key_first(info, self.possible_agents)

    def step(self, actions):
        '''Step the environment and return (observations, rewards, dones, infos)'''
        if not self.initialized:
            raise pufferlib.APIUsageError('step() called before reset()')
        if self.done:
            raise pufferlib.APIUsageError('step() called after environment is done')

        if isinstance(actions, np.ndarray):
            if not self.is_action_checked and len(actions) != self.num_agents:
                raise pufferlib.APIUsageError(
                    f'Actions specified as len {len(actions)} but environment has {self.num_agents} agents')

            actions = {agent: actions[i] for i, agent in enumerate(self.possible_agents)}

        # Postprocess actions and validate action spaces
        if not self.is_action_checked:
            for agent in actions:
                if agent not in self.possible_agents:
                    raise pufferlib.InvalidAgentError(agent, self.possible_agents)

            self.is_action_checked = check_space(
                next(iter(actions.values())),
                self.single_action_space
            )

        # Unpack actions from multidiscrete into the original action space
        unpacked_actions = {}
        for agent, atn in actions.items():
            if agent not in self.possible_agents:
                raise pufferlib.InvalidAgentError(agent, self.agents)

            if agent not in self.in_row:
                continue

            if self.is_atn_emulated:
                atn = nativize(atn, self.env_single_action_space, self.atn_dtype)
            elif agent in self.box_action_spaces:
                # Each agent uses the first values of a padded Box action
                space = self.box_action_spaces[agent]
                atn = atn[:space.low.size].reshape(space.shape)

            unpacked_actions[agent] = atn

        obs, rewards, dones, truncateds, infos = self.env.step(unpacked_actions)
        # TODO: Can add this assert once NMMO Horizon is ported to puffer
        # assert all(dones.values()) == (len(self.env.agents) == 0)
        for i, agent in enumerate(self.possible_agents):
            self.write_row(i, obs)
            acted = agent in unpacked_actions
            self.masks[i] = acted
            self.rewards[i] = rewards[agent] if acted else 0
            self.terminals[i] = acted and dones[agent]
            self.truncations[i] = acted and truncateds[agent] and not dones[agent]
            if self.terminals[i] or self.truncations[i]:
                if self.final_observations is not None:
                    self.final_observations[i] = self.observations[i]
                self.ended.add(agent)

        rewards = pad_agent_data(rewards, self.possible_agents, 0)
        dones = pad_agent_data(dones, self.possible_agents, True) # You changed this from false to match api test... is this correct?
        truncateds = pad_agent_data(truncateds, self.possible_agents, False)
        infos = key_first(infos, self.possible_agents)

        if self.ended.issuperset(self.agents):
            obs, _ = self.env.reset()
            self.ended = set()
            for i in range(self.num_agents):
                self.write_row(i, obs)

        self.in_row = obs.keys() - self.ended
        return self.dict_obs, rewards, dones, truncateds, infos

    def render(self):
        return self.env.render()

    def close(self):
        return self.env.close()

def key_first(infos, agents):
    '''Turn per-agent infos into {key: tuple of one value per agent}. Use None where an agent has no key.'''
    keys = dict.fromkeys(k for agent in agents for k in infos.get(agent, {}))
    return {k: tuple(infos.get(agent, {}).get(k) for agent in agents) for k in keys}

def pad_agent_data(data, agents, pad_value):
    return {agent: data[agent] if agent in data else pad_value
        for agent in agents}
 
def make_object(object_instance=None, object_creator=None, creator_args=[], creator_kwargs={}):
    if (object_instance is None) == (object_creator is None):
        raise ValueError('Exactly one of object_instance or object_creator must be provided')

    if object_instance is not None:
        if callable(object_instance) or inspect.isclass(object_instance):
            raise TypeError('object_instance must be an instance, not a function or class')
        return object_instance

    if object_creator is not None:
        if not callable(object_creator):
            raise TypeError('object_creator must be a callable')
        
        if creator_args is None:
            creator_args = []

        if creator_kwargs is None:
            creator_kwargs = {}

        return object_creator(*creator_args, **creator_kwargs)

def check_space(data, space):
    try:
        contains = space.contains(data)
    except:
        raise pufferlib.APIUsageError(
            f'Error checking space {space} with sample :\n{data}')

    if not contains:
        raise pufferlib.APIUsageError(
            f'Data:\n{data}\n not in space:\n{space}')
    
    return True

def _seed_and_reset(env, seed):
    if seed is None:
        # Gym bug: does not reset env correctly
        # when seed is passed as explicit None
        return env.reset()

    try:
        obs, info = env.reset(seed=seed)
    except:
        try:
            env.seed(seed)
            obs, info = env.reset()
        except:
            obs, info = env.reset()
            warnings.warn('WARNING: Environment does not support seeding.', DeprecationWarning)

    return obs, info

def gymnax_space_to_gym_space(space):
    if hasattr(space, 'number_of_dims_per_distribution'):
        return gymnasium.spaces.MultiDiscrete(np.asarray(space.number_of_dims_per_distribution))
    if hasattr(space, 'n'):
        return gymnasium.spaces.Discrete(space.n)

    return gymnasium.spaces.Box(np.full(space.shape, space.low, space.dtype),
        np.full(space.shape, space.high, space.dtype), dtype=space.dtype)

class GymnaxPufferEnv(pufferlib.PufferEnv):
    def __init__(self, env, env_params, num_envs=1, buf=None, seed=0):
        import jax

        self.single_observation_space = gymnax_space_to_gym_space(env.observation_space(env_params))
        self.single_action_space = gymnax_space_to_gym_space(env.action_space(env_params))
        self.num_agents = num_envs

        super().__init__(buf)
        no_limit = env_params.replace(max_timesteps=2**31 - 1)

        def reset(key):
            key, k_reset = jax.random.split(key)
            return key, *env.reset(k_reset, env_params)

        def step(key, state, action):
            key, k_step, k_reset = jax.random.split(key, 3)
            o_st, s_st, reward, term, info = env.step(k_step, state, action, no_limit)
            trunc = (s_st.timestep >= env_params.max_timesteps) & ~term
            done = term | trunc
            o_re, s_re = env.reset(k_reset, env_params)
            state = jax.tree.map(lambda x, y: jax.lax.select(done, x, y), s_re, s_st)
            obs = jax.lax.select(done, o_re, o_st)
            return key, obs, state, reward, term, trunc, o_st, info

        self.key_fn = jax.vmap(jax.random.PRNGKey)
        self.reset_fn = jax.jit(jax.vmap(reset))
        self.step_fn = jax.jit(jax.vmap(step))
        self.seed(seed)

    def seed(self, seed):
        self.keys = self.key_fn(1 + seed*self.num_agents + np.arange(self.num_agents))

    def reset(self, seed=None):
        if seed is not None:
            self.seed(seed)

        self.keys, obs, self.state = self.reset_fn(self.keys)
        self.observations[:] = np.asarray(obs)
        self.episode_returns = np.zeros(self.num_agents, dtype=np.float32)
        self.episode_lengths = np.zeros(self.num_agents, dtype=np.int32)
        return self.observations, []

    def step(self, actions):
        (self.keys, obs, self.state, rewards, terminals, truncations,
            final_obs, info) = self.step_fn(self.keys, self.state, actions)
        self.observations[:] = np.asarray(obs)
        self.rewards[:] = np.asarray(rewards)
        self.terminals[:] = np.asarray(terminals)
        self.truncations[:] = np.asarray(truncations)
        self.episode_returns += self.rewards
        self.episode_lengths += 1

        infos = []
        ended = np.flatnonzero(self.terminals | self.truncations)
        if len(ended) > 0:
            if self.final_observations is not None:
                self.final_observations[ended] = np.asarray(final_obs)[ended]

            info = {k: np.asarray(v) for k, v in info.items()}
            info['episode_return'] = self.episode_returns
            info['episode_length'] = self.episode_lengths
            infos = [{k: v[i].item() for k, v in info.items()} for i in ended]
            self.episode_returns[ended] = 0
            self.episode_lengths[ended] = 0

        return self.observations, self.rewards, self.terminals, self.truncations, infos
