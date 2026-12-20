import pickle
import networkx as nx
import matplotlib.pyplot as plt

with open('/home/dinzhir/MadRacer/output/5bcf6a0591037900144c3976/graph.pkl', 'rb') as f:
    graph = pickle.load(f)

plt.figure(figsize=(12, 12))
nx.draw(graph, node_size=5, width=0.5)
plt.show()
