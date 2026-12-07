# SiteTune-STM

SiteTune-STM 是面向 Nanonis 扫描隧道显微镜的分子操纵软件，支持 I–V 定点施压和量子围栏构筑。通过样本地图完成扫图、分子标注与识别、落点规划和前后图复核。

## 创建环境

在 Windows 的 Anaconda Prompt 中进入项目目录。

```bat
conda env create -f environment.yml
```

## 运行

```bat
conda activate sitetune-stm
python -m sitetune_stm
```

使用真机前，开启 Nanonis TCP 接口，在 Help/About 核对 RT Engine 版本。将下例的版本号和说明替换为核对结果，启动后点击「连接」。

```bat
python -m sitetune_stm --actual-build 13520 --version-evidence "已核对 Nanonis Help/About 的 RT Engine R13520"
```

连接地址和端口选项见 `python -m sitetune_stm --help`。

I–V 模式随仓库提供已训练的 YOLO26n OBB 权重。初扫和局部实扫完成后，界面进入「实验操纵」，可直接使用识别结果开始实验。

量子围栏默认实扫并打开第一个推荐格。选好要移除的分子后，软件在概览图的平坦裸金候选区自动选择未用过的清针点，并记录每次使用的坐标。复扫时沿分子朝向提取经过落点的 Z 高度剖面，比较操作前后以确认原位是否空缺。
