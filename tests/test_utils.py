import sys
import gymnasium

import pufferlib

def test_suppress():
    with pufferlib.Suppress():
        gymnasium.make('CartPole-v1')
        print('stdout (you should not see this)', file=sys.stdout)
        print('stderr (you should not see this)', file=sys.stderr)

if __name__ == '__main__':
    test_suppress()