##### Logan Kelsch - September 2025 #####
##### Fate Happens Now, You Decide. #####

## Multi-Expression Programming Engine ##

I am tired of working with partial libraries and not having fully optimized code
and poor generalization options when training complex models or searching
the featurespace.

I am writing up this set of scripts ultimately to have a fully implementable
featurespace searching engine using the concept of multi-expression programming.

I have chosen Multi-Expression Programming for several reasons:

- After an extensive amount of time working with Neural Networks and other currently
popular machine learning approaches, I have come to appreciate the unmatched importance
of feature selection / creation.

- Without adequate methods of interpreting provided information, even the greatest
n-dimension machine learning approach cannot solve for some targetspace.

- After another extensive amount of time working on Genetic Programming approaches
and discovering the limitless capacity, I have recognized that this area is most fruitful.

- I later learned about Multi-Expression programming by chance, and acknowledged that it
encompasses all searching ability of Genetic Programming, Genetic Algorithms, as all solutions
discovered by those approaches can be defined (linear, not tree like) within MEP approaches.

With this, and the extremely limited research in the area, I am deciding to build an all in one
method of searching the featurespace at great speeds.

This approach will contain a large collection of potential transformations F
applicable to some genes G that are operations on terminal(s) T or other genes G.

## APPROACH ##

### Generation ###

- chromosomes (C) of instructions (g_i) are generated in large batches and evaluated.

### Retention ###

- A nucleus (N) of maximum length n contains all genes of highest scoring or value C
- Scores and value of all C in N are stored in an information variable (N_i)
  - This holds instructions (containing indices of parent and child genes), fitness values,
    and UCB scores (Exploitation vs exploration, for expansion 
    of reproduction step outside of mutation and intra-era crossover)
- A matrix of instantiated values of N (N_x) for avoiding magnitudes of repeated computation.
  - N_x is only generated and retained if reproduction is open to inter-era crossover

- Potentially, if it is found beneficial, length n of N,N_i,N_x may be extended outside of
  the memory bounds of a computer and a seperate variable would be made for paging in data 
  from long term memory to short term.

### Evaluation ###

- C can be evaluated against a target vector (t) or target matrix (T).
  - A target matrix would be chosen in an attempt to better generalize the fitness on the spot.