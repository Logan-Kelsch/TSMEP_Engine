

class Chromosome:
	'''
	As far as I am now, this class should contain nothing but 
	instructions (gene sequence)
	'''

	def __init__(
		self,
		genes	:	list	=	[],
		length	:	int		=	0
	)	->	None:
		self.genes  = genes
		self.length = length


class gene:
	'''
	As far as I am now, this class shoudl contain nothing but
	instruction encrypting

	INSTRUCTIONS ARE WRITTEN IN POSTFIX NOTATION

	APPLICATION SPECIFIC NOTATIONS
	
	F - function, followed by ID
	T - terminal (sensor), followed by column index
	G - gene     (sensor), followed by index offset (no sign)
	a/k/d/d_ - parameter, followed by int/float value

	example sequence of genes that consist of 
	g1: 3rd raw feature
	g2: 2nd raw feature
	g3: average of g2 over window 54
	g4: sum of g1 and g3
	g5: hawkes process function on g4 with kappa of 0.2321

	g1: 'T2'
	g2: 'T1'
	g3: 'G1F6d54'
	g4: 'G2G1F7'
	g5: 'G1F9k0.2321'
	
	'''

	def __init__(
		self,
		exp	:	str	=	''
	)	->	None:
		self.exp = exp

	@property
	def exp(self):
		return self.exp
	
	@exp.setter
	def exp(self, new:str):
		self.exp

