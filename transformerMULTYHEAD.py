import numpy as np
import random 
X=np.array([[1.0,0.0,1.0,1.0],
            [0.0,0.0,1.0,0.0],
            [1.0,0.0,1.0,0.0]])
Q_W=np.random.randn(4,4)
K_W=np.random.randn(4,4)
V_W=np.random.randn(4,4)
Q=X@Q_W 
K=X@K_W
V=X@V_W
score=Q @K.T
simpler=score/np.sqrt(4)
softmax = np.exp(simpler) / np.sum(np.exp(simpler), axis=1, keepdims=True)
last=softmax @ V
agent1=np.random.randn(4,8)
agent1_bias=np.zeros(8)
activiation_function=np.maximum(0,last @agent1+agent1_bias)
boss=np.random.randn(8,4)
boss_bias=np.zeros(4)
outpute=activiation_function @ boss+ boss_bias
print(outpute.shape)