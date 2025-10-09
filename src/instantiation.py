'''
STRUCTURE OF INSTANTIATION: Kelsch - 10/9/2025

Instantiation takes some gene expression and transforms it into
vectors of information for some given time series data (with 
provided source interpretation).

Given some string variable containing "gene expressions" we call g_i
(~maximally compacted instruction set) we call C

we first use declared transcript function to translate this expression
C into a synonymous variable to oplist we will call instruction_list.

this instruction_list variable is a list and each item
will either be a tuple, list, or dict, containing each
vector f_i information of length C.

Since these instructions are ALL building off of either
previous g_i or terminal genes, a variable named
dependancy_list is created that is a list of lists
that contains each potential set of operations
that can be done in any instance in parallel.
The values inside the nested list is purely indices
i for g_i being addressed.

This dependancy_list is then broken further into 
another variable that says what operations can be done
and on which i for g_i. This is calculated through 
shortest common supersequence. This is in the form of 
lists in list, where each sublist contains a 
transformation key and indices that this transformation is
being made on.

FUNCTIONS THAT MUST BE DEVELOPED FOR THIS:

Instruction realization function:
- turns gene expr string into instruction_list

Dependancy realization function:
- Collects order of computational preceeding g_i for g_j

Computation schedule realization function:
- Collects order and index of operations for all operations in C

shortest common supersequence function:
- takes the shortest common supersequence for each dependancy grouping

instantiation function:
- interprets computation schedule and locations and calls 
  all operations to generate real feature data from provided dataset.
- Also will need to coordinate paging genes in and out of memory, if
  we decide to build C with extreme length.
'''




