# pip install mpl-interactions
import numpy as np
import matplotlib.pyplot as plt
from mpl_interactions import zoom_factory, panhandler

x = np.linspace(0, 10, 500)
fig, ax = plt.subplots()
ax.plot(x, np.sin(x))

disconnect_zoom = zoom_factory(ax)  # 开启鼠标滚轮缩放
pan_handler = panhandler(fig)       # 开启鼠标右键拖拽平移

plt.show()