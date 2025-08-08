import torch
import pufferlib.vector
import pufferlib.ocean
from pufferlib import pufferl

# Managing your own trainer
if __name__ == '__main__':
    env_name = 'puffer_breakout'
    args = pufferl.load_config('puffer_breakout')
    args["train"]['device'] = "mps"
    pufferl.train('puffer_breakout', args)