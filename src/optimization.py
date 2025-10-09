'''
This file will contain many cool and complicated and important things! Kelsch 10/9/2025

First off, we will use characteristics of MCTS to properly direct our choices
in transformation function selection, and variable selection for some new gene g_i.

The main characteristic we will use is the metric Upper Confidence Bound 1 (UCB)
which is described best as a measure of exploitation of better and more well
known states against exploratino of lesser known states.
"Exploitation vs Exploration".


UCB for deciding transformation function:
- we will interpret n predecessor genes g_p(_n) transormation function as states
- number n of predecessors will likely remain 1, but may later be 
  extended into a flexible or growing length depending on the behavior
  of this metric in tandem with the rate of solution discovery made by this approach.

Methods of deciding transformation parameters (ex: kappa):
- The realistic ability to make any generated function differentiable is unknown
  -  so we do not know if we can develop any form of (non-blind) gradient descent just yet.
  - and I REALLY dont feel like writing another clunky slow barely effective custom blind gradient descent alg.
- UCB's "exploration vs exploitation" concept could be applied to a 
  continuous space to form local maxima and minima for value selection. 
  (this may exist already, or may need to hand make it, no idea)
  - I believe UCB can also be used to generate and divide bins of a given continuous range.

'''
