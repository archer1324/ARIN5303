"""
项目环境设置脚本
自动创建虚拟环境并安装所有依赖
"""

import os
import subprocess
import sys
from pathlib import Path

def setup_environment():
    """设置Python虚拟环境"""
    project_root = Path(__file__).parent
    venv_path = project_root / ".venv"
    
    print("=" * 60)
    print("EMBER 恶意软件检测项目 - 环境设置")
    print("=" * 60)
    
    # 检查Python版本
    print(f"\n[✓] Python版本: {sys.version}")
    
    # 创建虚拟环境
    if not venv_path.exists():
        print(f"\n[→] 创建虚拟环境: {venv_path}")
        subprocess.run([sys.executable, "-m", "venv", str(venv_path)], check=True)
        print("[✓] 虚拟环境创建成功")
    else:
        print(f"[✓] 虚拟环境已存在: {venv_path}")
    
    # 获取pip路径
    if sys.platform == "win32":
        pip_path = venv_path / "Scripts" / "pip"
        python_path = venv_path / "Scripts" / "python"
    else:
        pip_path = venv_path / "bin" / "pip"
        python_path = venv_path / "bin" / "python"
    
    # 升级pip
    print(f"\n[→] 升级pip...")
    subprocess.run([str(pip_path), "install", "--upgrade", "pip"], check=True)
    print("[✓] pip已升级")
    
    # 安装依赖
    requirements_path = project_root / "requirements.txt"
    if requirements_path.exists():
        print(f"\n[→] 从 {requirements_path} 安装依赖...")
        subprocess.run([str(pip_path), "install", "-r", str(requirements_path)], 
                      check=True)
        print("[✓] 所有依赖已安装")
    else:
        print(f"[!] 找不到 {requirements_path}")
        sys.exit(1)
    
    # 创建项目目录
    print(f"\n[→] 创建项目目录...")
    directories = [
        project_root / "data" / "ember2018",
        project_root / "data" / "processed",
        project_root / "results" / "models",
        project_root / "results" / "metrics",
        project_root / "results" / "plots",
    ]
    for d in directories:
        d.mkdir(parents=True, exist_ok=True)
        print(f"  ✓ {d}")
    
    print("\n" + "=" * 60)
    print("✓ 环境设置完成！")
    print("=" * 60)
    print("\n后续步骤:")
    print("1. 激活虚拟环境:")
    if sys.platform == "win32":
        print(f"   .\\{venv_path.name}\\Scripts\\activate")
    else:
        print(f"   source {venv_path.name}/bin/activate")
    print("\n2. 下载EMBER 2018数据集:")
    print("   https://ember.elastic.co/ember_dataset_2018_2.tar.bz2")
    print("   解压到: data/ember2018/")
    print("\n3. 启动Jupyter:")
    print("   jupyter notebook")
    print("\n4. 打开Notebook: notebooks/00_feature_selection.ipynb")
    print("\n" + "=" * 60)

if __name__ == "__main__":
    setup_environment()
