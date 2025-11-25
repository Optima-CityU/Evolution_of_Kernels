<h1 align="center">内核演化：基于大语言模型的RISC-V内核自动优化</h1>

<div align="center">

![GitHub 发布版本（按日期包括预发布）](https://img.shields.io/github/v/release/Optima-CityU/Evolution_of_Kernels?include_prereleases)
![GitHub 最后提交](https://img.shields.io/github/last-commit/Optima-CityU/Evolution_of_Kernels)
![维护状态](https://img.shields.io/badge/Maintained%3F-yes-brightgreen.svg)
![GitHub issues](https://img.shields.io/github/issues-raw/Optima-CityU/Evolution_of_Kernels)
![GitHub 拉取请求](https://img.shields.io/github/issues-pr/Optima-CityU/Evolution_of_Kernels)
![GitHub](https://img.shields.io/github/license/Optima-CityU/Evolution_of_Kernels)

**重要提示**：这是一个非常早期的版本，尚未准备好大规模使用。

我们正在与合作伙伴努力提供更稳定和用户友好的版本。[路线图](#路线图)如下所示。

</div>

## 关于本项目
内核演化（EoK）是一个开源平台，利用大语言模型（LLMs）进行自动内核优化。详细信息请参考[论文](https://arxiv.org/abs/2509.14265)，包括概述、方法论和基准测试结果。

# 目录

- [目录](#目录)
- [入门指南](#入门指南)
- [快速开始/演示](#快速开始演示)
  - [先决条件](#先决条件)
  - [安装](#安装)
- [使用方法](#使用方法)
- [路线图](#路线图)
- [贡献](#贡献)
- [引用](#引用)
- [许可证](#许可证)

# 入门指南

# 快速开始/演示
我们正在优先开发一个易于部署的演示版本。敬请期待！

您可以查看[路线图](#路线图)获取更多信息。

## 先决条件

您需要准备两个具有不同IP地址的节点分别用于内核演化和测试。不过，我们正在研究一种更便捷的部署方式。

此外，我们使用 `uv` 来设置环境。Conda 或 pip 也能正常工作；但我们没有进行任何测试。欢迎任何人进行测试并向我们提供反馈。

容器化版本正在开发中。但是，硬件要求仍在测试中，并且现有证据表明容器化版本在内核评估方面可能导致较大误差。

## 安装

1. 填写 config.toml

3. 在主机设备上运行 main.py ("uv run main.py")
4. task_initializing 成功后，运行 task_hosting.py 在设备上并行演化内核
5. 类似地，在设备上使用 uv 设置环境，然后在设备上运行 task_hosting.py 进行内核演化
6. 收集来自设备的结果，并运行 gen_report.py 生成最终报告

[(返回顶部)](#目录)

# 使用方法
[(返回顶部)](#目录)

# 路线图

- [x] 支持异步算子性能评估
- [ ] 支持单设备部署以供用户测试
- [ ] 提供更稳定和用户友好的部署文档
- [ ] 支持更多类型的设备/内核
    - [ ] 华为昇腾 / CANN
    - [ ] Nvidia GeForce / CUDA
    - [ ] AMD / ROCm
- [ ] 支持自定义方法
    - [ ] [LLM4AD](https://github.com/Optima-CityU/LLM4AD)
    - [ ] 模块化设计

有关提议功能（以及已知问题）的完整列表，请参见[开放问题](https://github.com/Optima-CityU/Evolution_of_Kernels/issues)。

# 贡献
我们非常欢迎任何形式的贡献，包括开发代码和改进想法来提升我们的平台。
+ **问题报告：** 如果您发现错误或对正确性有任何疑虑，请向我们报告[问题](https://github.com/Optima-CityU/Evolution_of_Kernels/issues)。
+ **商业用途：** 如果您打算将LLM4AD用于任何盈利目的，请联系我们[邮箱](mailto:siyuan.chen@my.cityu.edu.hk)。

[(返回顶部)](#目录)

# 引用

如果您觉得EoK有帮助，请引用：

```bibtex
@misc{chen2025evolutionkernelsautomatedriscv,
      title={Evolution of Kernels: Automated RISC-V Kernel Optimization with Large Language Models},
      author={Siyuan Chen and Zhichao Lu and Qingfu Zhang},
      year={2025},
      eprint={2509.14265},
      archivePrefix={arXiv},
      primaryClass={cs.SE},
      url={https://arxiv.org/abs/2509.14265},
}
```

# 许可证
根据MIT许可证分发。详见 `LICENSE` 文件获取更多信息。

[(返回顶部)](#目录)