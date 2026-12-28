import pufferlib.emulation

from pufferlib.ocean import env_creator

env = env_creator('puffer_spaces')()
env.reset()
env.step([1,0])
breakpoint()
