"""
download_data.py - 下载文言文-白话文平行语料数据集

支持的数据源：
1. HuggingFace: supermy/c2m (96万句对，推荐)
2. Kaggle: hushiyang/ancient-chinese (260MB JSONL)
3. 生成示例数据（无网络时使用）

用法：
    # 从 HuggingFace 下载（推荐，速度快）
    python code/script/download_data.py --source huggingface --output_dir data

    # 从 Kaggle 下载
    python code/script/download_data.py --source kaggle --kaggle_dataset hushiyang/ancient-chinese --output_dir data

    # 生成示例数据（测试用）
    python code/script/download_data.py --source demo --output_dir data --num_samples 500
"""

import argparse
import json
import os
import random
import sys


def download_from_huggingface(output_dir: str, num_samples: int = None) -> str:
    """
    从 HuggingFace 下载 supermy/c2m 数据集（文言文-现代文平行语料，96万句对）。
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("ERROR: datasets package not installed.")
        print("Install with: pip install datasets")
        sys.exit(1)

    print("Downloading supermy/c2m dataset from HuggingFace...")
    print("This dataset contains ~960k classical-modern Chinese parallel sentence pairs.")

    # 加载数据集
    dataset = load_dataset("supermy/c2m", split="train", trust_remote_code=True)
    print(f"Downloaded {len(dataset)} pairs")

    # 转换格式
    pairs = []
    for item in dataset:
        # 数据集字段可能是 source/target 或 classical/vernacular
        cls_text = item.get("source", item.get("classical", "")).strip()
        ver_text = item.get("target", item.get("vernacular", "")).strip()
        if cls_text and ver_text:
            pairs.append({
                "classical": cls_text,
                "vernacular": ver_text,
            })

    if num_samples and len(pairs) > num_samples:
        random.seed(42)
        pairs = random.sample(pairs, num_samples)
        print(f"Sampled {len(pairs)} pairs")

    # 保存
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "parallel_corpus.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(pairs, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(pairs)} pairs to {output_path}")
    return output_path


def download_from_kaggle(dataset_name: str, output_dir: str) -> str:
    """
    从 Kaggle 下载数据集。
    需要先安装 kaggle CLI 并配置 API key。
    """
    try:
        import kaggle
    except ImportError:
        print("ERROR: kaggle package not installed.")
        print("Install with: pip install kaggle")
        print("Then set up your Kaggle API credentials: https://www.kaggle.com/docs/api")
        sys.exit(1)

    print(f"Downloading {dataset_name} from Kaggle...")
    os.makedirs(output_dir, exist_ok=True)

    kaggle.api.dataset_download_files(
        dataset_name,
        path=output_dir,
        unzip=True,
    )

    # 查找下载的文件
    downloaded_files = []
    for f in os.listdir(output_dir):
        if f.endswith(('.json', '.jsonl', '.zip')):
            downloaded_files.append(f)

    print(f"Downloaded files: {downloaded_files}")

    # 尝试找到主要数据文件
    jsonl_file = None
    for f in downloaded_files:
        if 'ancient' in f.lower() or 'classical' in f.lower() or 'parallel' in f.lower():
            if f.endswith('.jsonl'):
                jsonl_file = os.path.join(output_dir, f)
                break

    if jsonl_file:
        print(f"Found data file: {jsonl_file}")
        return jsonl_file
    else:
        print("WARNING: Could not auto-detect data file. Please specify manually.")
        return os.path.join(output_dir, downloaded_files[0]) if downloaded_files else ""


def generate_demo_data(output_dir: str, num_samples: int = 500) -> str:
    """
    生成示例平行语料（用于测试流程，数据质量有限）。
    从常见的文言文名句及其白话翻译构造。
    """
    print(f"Generating {num_samples} demo parallel pairs...")

    # 基础模板（文言文 → 白话文）
    templates = [
        ("学而时习之，不亦说乎？", "学习并且时常温习，不是很愉快吗？"),
        ("有朋自远方来，不亦乐乎？", "有志同道合的朋友从远方来，不也很高兴吗？"),
        ("人不知而不愠，不亦君子乎？", "别人不了解我，我却不生气，不也是君子吗？"),
        ("温故而知新，可以为师矣。", "温习旧知识从而获得新的理解，就可以做老师了。"),
        ("学而不思则罔，思而不学则殆。", "只学习不思考就会迷惑，只思考不学习就会危险。"),
        ("知之为知之，不知为不知，是知也。", "知道就是知道，不知道就是不知道，这才是智慧。"),
        ("三人行，必有我师焉。", "几个人一起走路，其中一定有可以做我老师的人。"),
        ("逝者如斯夫，不舍昼夜。", "时间就像这河水一样流逝，日夜不停。"),
        ("己所不欲，勿施于人。", "自己不想要的，不要施加给别人。"),
        ("君子坦荡荡，小人长戚戚。", "君子心胸开阔坦荡，小人经常忧愁不安。"),
        ("岁寒，然后知松柏之后凋也。", "到了寒冷的季节，才知道松柏是最后凋谢的。"),
        ("知者不惑，仁者不忧，勇者不惧。", "智慧的人不迷惑，仁德的人不忧愁，勇敢的人不畏惧。"),
        ("君子和而不同，小人同而不和。", "君子和谐相处但不盲从附和，小人盲从附和但不能和谐相处。"),
        ("工欲善其事，必先利其器。", "工匠要做好他的工作，一定要先让他的工具锋利。"),
        ("人无远虑，必有近忧。", "人没有长远的考虑，一定会有眼前的忧虑。"),
        ("道不同，不相为谋。", "志向不同，就不能在一起谋划事情。"),
        ("当仁不让于师。", "遇到应该做的事，就是对老师也不必谦让。"),
        ("君子谋道不谋食。", "君子追求的是道义而不是衣食。"),
        ("不在其位，不谋其政。", "不在那个职位上，就不考虑那方面的政事。"),
        ("欲速则不达，见小利则大事不成。", "急于求成反而达不到目的，贪图小利就办不成大事。"),
        ("天下兴亡，匹夫有责。", "国家的兴盛与灭亡，每一个普通人都有责任。"),
        ("先天下之忧而忧，后天下之乐而乐。", "在天下人忧愁之前先忧愁，在天下人快乐之后才快乐。"),
        ("出淤泥而不染，濯清涟而不妖。", "从淤泥中生长出来却不被污染，经过清水洗涤却不显得妖艳。"),
        ("山不在高，有仙则名。", "山不在于高，有仙人居住就会出名。"),
        ("水不在深，有龙则灵。", "水不在于深，有蛟龙潜藏就会显灵。"),
        ("斯是陋室，惟吾德馨。", "这是简陋的房子，只是因为我的品德美好就不觉得简陋了。"),
        ("海内存知己，天涯若比邻。", "四海之内有知心朋友，即使远在天边也像近邻一样。"),
        ("落霞与孤鹜齐飞，秋水共长天一色。", "落日的余晖和孤独的野鸭一起飞翔，秋天的江水和辽阔的天空浑然一色。"),
        ("物华天宝，龙光射牛斗之墟。", "万物的精华都是天然的宝物，宝剑的光芒直射到牛斗二星的区域。"),
        ("人杰地灵，徐孺下陈蕃之榻。", "人物杰出是因为大地有灵气，徐孺子使得陈蕃为他放下坐榻。"),
        ("老当益壮，宁移白首之心？", "年纪老迈应当更加壮志凌云，怎能在白头时改变心志？"),
        ("穷且益坚，不坠青云之志。", "处境困厄应当更加坚定，不能放弃高远的志向。"),
        ("东隅已逝，桑榆非晚。", "早晨已经过去，珍惜黄昏还不算晚。"),
        ("北海虽赊，扶摇可接。", "北海虽然遥远，乘着旋风还可以到达。"),
        ("酌贪泉而觉爽，处涸辙以犹欢。", "喝了贪泉的水却觉得心神清爽，处在干涸的车辙中依然心情欢快。"),
        ("关山难越，谁悲失路之人？", "关山难以逾越，有谁同情迷失道路的人？"),
        ("萍水相逢，尽是他乡之客。", "像浮萍一样偶然相遇，都是异乡的旅客。"),
        ("怀帝阍而不见，奉宣室以何年？", "思念皇宫却看不见，什么时候才能在宣室被召见呢？"),
        ("嗟乎！时运不齐，命途多舛。", "唉！时运不顺，命运多灾多难。"),
        ("冯唐易老，李广难封。", "冯唐容易衰老，李广难得封侯。"),
    ]

    # 扩展更多示例（基于模板生成变体）
    extended_pairs = []
    for i in range(num_samples):
        base_idx = i % len(templates)
        cls_base, ver_base = templates[base_idx]

        # 添加一些变化（模拟不同语境）
        variations = [
            (cls_base, ver_base),
            (f"子曰：「{cls_base}」", f"孔子说：「{ver_base}」"),
            (f"古人云：{cls_base}", f"古人说：{ver_base}"),
        ]
        var_idx = (i // len(templates)) % len(variations)
        cls_text, ver_text = variations[var_idx]

        extended_pairs.append({
            "classical": cls_text,
            "vernacular": ver_text,
        })

    # 保存
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "parallel_corpus.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(extended_pairs, f, ensure_ascii=False, indent=2)

    print(f"Generated {len(extended_pairs)} demo pairs")
    print(f"Saved to {output_path}")
    print("NOTE: This is demo data for testing the pipeline only.")
    print("      For actual training, use --source huggingface or --source kaggle.")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Download classical-vernacular parallel corpus")
    parser.add_argument(
        "--source", type=str, default="huggingface",
        choices=["huggingface", "kaggle", "demo"],
        help="Data source (default: huggingface)",
    )
    parser.add_argument(
        "--output_dir", type=str, default="data",
        help="Output directory",
    )
    parser.add_argument(
        "--kaggle_dataset", type=str, default="hushiyang/ancient-chinese",
        help="Kaggle dataset name (for --source kaggle)",
    )
    parser.add_argument(
        "--num_samples", type=int, default=None,
        help="Number of samples to use (optional, for sampling large datasets)",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Downloading Classical-Vernacular Chinese Parallel Corpus")
    print("=" * 60)
    print(f"Source: {args.source}")
    print(f"Output dir: {args.output_dir}")
    print("=" * 60)

    if args.source == "huggingface":
        output_path = download_from_huggingface(args.output_dir, args.num_samples)
    elif args.source == "kaggle":
        output_path = download_from_kaggle(args.kaggle_dataset, args.output_dir)
    elif args.source == "demo":
        num_samples = args.num_samples or 500
        output_path = generate_demo_data(args.output_dir, num_samples)
    else:
        print(f"Unknown source: {args.source}")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("Download complete!")
    print(f"Data file: {output_path}")
    print("=" * 60)
    print("\nNext step: Prepare the data for training")
    print(f"  python code/script/prepare_data.py --input {output_path} --output_dir {args.output_dir}")


if __name__ == "__main__":
    main()
