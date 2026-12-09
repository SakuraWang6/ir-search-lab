"""Assemble an offline course package from an explicit allowlist."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED
from .freeze import ROOT, OUT, VARIANTS, sources


def collect():
    final = OUT/"test_final"
    cfg = json.loads((OUT/"frozen.json").read_text())
    if cfg["code_sha256"] != sources():
        raise ValueError("Source changed after freeze")
    info = json.loads((final/"run_info.json").read_text())
    if (info["split"]!="test" or info["method"]!="ir-lab-"+cfg["selected"]+"-v2"
            or info["model"]!=cfg["choices"][cfg["selected"]]["model"]):
        raise ValueError("Mismatch between frozen method and final results")
    subprocess.run([sys.executable,str(ROOT/".local/course/check_results.py"),"--split","test",
                    "--run-dir",str(final),"--submission"],check=True)
    subprocess.run([sys.executable,str(ROOT/"tests/verify_training.py"),"--a1",str(OUT/"dev_a1")],check=True)
    if subprocess.check_output(["git","status","--porcelain"],cwd=ROOT).strip():
        raise ValueError("Commit the sources before packaging")
    files={}
    for name in subprocess.check_output(["git","ls-files"],cwd=ROOT,text=True).splitlines():
        if name in ("run.sh","prepare.py","README.md","EXPERIMENTS.md","RESULTS.md") or (
            name.startswith(("src/","training/","tests/","experiments/"))
            and name.endswith((".py",".sh",".txt",".json"))):
            files["code/"+name]=ROOT/name
    files["test_final/results.jsonl"]=final/"results.jsonl"
    files["test_final/run_info.json"]=final/"run_info.json"
    traces=list((final/"traces").glob("*.jsonl"))
    if len(traces)!=50:
        raise ValueError("Need exactly 50 traces")
    for path in traces:
        files["test_final/traces/"+path.name]=path
    for name in ("adapters.safetensors","adapter_config.json"):
        files["adapter/"+name]=OUT/"policy_fit/adapter"/name
    for filename in ("frozen.json","comparison.json","recall.json","train_fusion.json","train_dense_fusion.json",
                     "policy_fit/summary.json","policy_data/summary.json","policy_fit/masks.json"):
        files["experiments/"+filename]=OUT/filename
    for path in (OUT/"policy_fit").glob("epoch_*/steps.json"):
        files["experiments/"+str(path.relative_to(OUT))]=path
    for mode in VARIANTS+["teacher"]:
        name="train_teacher" if mode=="teacher" else "dev_"+mode
        for filename in ("run_info.json","metrics.json","per_query.csv"):
            files[f"experiments/{name}/{filename}"]=OUT/name/filename
    return files, cfg["selected"]


def package(target):
    files,selected=collect()
    manifest={}
    temporary=target.with_suffix(".partial")
    if target.exists():
        raise FileExistsError(target)
    with ZipFile(temporary,"w",compression=ZIP_DEFLATED,compresslevel=6) as z:
        for name,path in sorted(files.items()):
            data=path.read_bytes()
            empty_allowed = name.endswith("/__init__.py") or name.startswith("test_final/traces/")
            if (not data and not empty_allowed) or (name.startswith("code/") and b"/" + b"Users/" in data):
                raise ValueError("Empty or nonportable source: "+name)
            manifest[name]=hashlib.sha256(data).hexdigest()
            z.writestr(name,data)
        z.writestr("SHA256.json",json.dumps(manifest,indent=2))
        z.writestr("复现说明.txt",f"""本包按要求暂不含实验报告，组长姓名留待填写。
所有源码和依赖见 code，正式统计和逐题指标见 experiments，实际训练权重见 adapter，测试结果见 test_final。
code/RESULTS.md 仅为早期预实验，最终选型见 experiments/frozen.json，完整对照见 experiments/comparison.json。
复现方法为 {selected}。将教师提供的解压目录 IR_2026_Project 放在 code 旁边，进入 code，按 EXPERIMENTS.md 配置 Python 3.11 和本地模型。
如复现 A1，请将 ADAPTER 设为 ../adapter。统一运行入口如下，输出目录需为新目录。
ADAPTER=../adapter bash run.sh test output/reproduction {selected}
测试集仅检查格式。请勿使用测试反馈调参。课程数据和日志不公开发布。
""")
    with ZipFile(temporary) as z:
        assert z.testzip() is None
        assert all(hashlib.sha256(z.read(name)).hexdigest()==value for name,value in manifest.items())
    temporary.replace(target)
    print(target,target.stat().st_size,"bytes",len(manifest),"verified files")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=OUT/"IR大作业_组长姓名.zip")
    package(ap.parse_args().output)
