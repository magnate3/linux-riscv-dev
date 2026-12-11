

```
yum install -y wqy-microhei-fonts 或 apt-get install -y fonts-wqy-microhei
```


```
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

# 替换为服务器上实际存在的字体路径（可通过 fc-list :lang=zh 命令查看）
font_prop = FontProperties(fname='/usr/share/fonts/wqy-microhei/wqy-microhei.ttc')

plt.title('HWC内存布局与SIMD向量加载', fontproperties=font_prop)
plt.xlabel('物理内存地址', fontproperties=font_prop)

```