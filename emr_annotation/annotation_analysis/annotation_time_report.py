"""Render reproducible, text-free timing figures and tables from audited runs."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def render(timing_path, speed_path, output_dir):
    # Optional plotting dependencies are imported only when producing figures.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties

    timing, speed = read(timing_path), read(speed_path)
    if output_dir.exists():
        raise ValueError('Output must be a new run directory')
    output_dir.mkdir(parents=True)
    font = FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    plt.rcParams.update({'font.family': font.get_name(), 'axes.unicode_minus': False,
                         'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), layout='constrained')
    fig.suptitle('病历长度、人工标注记录耗时与当前组合模型预测耗时', fontsize=21, fontweight='bold')
    blue, teal = '#176B92', '#15948C'
    for ax, records, title, ylabel, color in (
        (axes[0, 0], timing['length_histogram'], '病历长度分布（182例）', '病历数', blue),
        (axes[0, 1], timing['annotation_time_histogram'], '单次标注记录耗时分布（364次）', '标注次数', teal)):
        bars = ax.bar([r['label'] for r in records], [r['count'] for r in records], color=color, width=.65)
        ax.bar_label(bars, padding=4)
        ax.set_title(title, fontsize=15, pad=14)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, max(r['count'] for r in records)*1.2)
        ax.grid(axis='y', alpha=.18)
        ax.set_axisbelow(True)
        ax.tick_params(axis='x', labelsize=10)
    axes[0, 0].set_xlabel('原文字符数；不截断、不清洗')
    paired = [r for r in timing['case_rows'] if r['paired_mean_seconds'] is not None]
    ax = axes[1, 0]
    ax.scatter([r['characters'] for r in paired], [r['paired_mean_seconds']/60 for r in paired],
               s=22, alpha=.65, color=blue, edgecolors='none')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_title('长度与双人平均记录耗时（182例）', fontsize=15, pad=14)
    ax.set_xlabel('原文字符数（对数轴）'); ax.set_ylabel('两人平均记录耗时／分钟（对数轴）')
    ax.grid(alpha=.18, which='both')
    summary = timing['summary']
    ax.text(.04, .95, f"Spearman ρ = {summary['spearman_case_length_vs_paired_mean']:.3f}\nPearson r = {summary['pearson_case_length_vs_paired_mean']:.3f}",
            transform=ax.transAxes, va='top', color=blue, fontsize=12)
    ax = axes[1, 1]
    ax.scatter([r['characters'] for r in speed['rows']], [r['milliseconds'] for r in speed['rows']],
               s=22, alpha=.65, color=teal, edgecolors='none')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_title('当前组合模型预热后完整预测（182例×3次）', fontsize=15, pad=14)
    ax.set_xlabel('原文字符数（对数轴）'); ax.set_ylabel('逐例3次中位耗时／毫秒（对数轴）')
    ax.grid(alpha=.18, which='both')
    ax.text(.04, .95, f"全体P50 {speed['summary']['p50_ms']:.1f} ms\n全体P95 {speed['summary']['p95_ms']:.1f} ms",
            transform=ax.transAxes, va='top', color=teal, fontsize=12)
    fig.supxlabel('lead_time为平台记录耗时，保留极端值，不能直接等同实际操作工时；模型计时不含权重加载、网络与排队。', fontsize=11)
    fig.savefig(output_dir/'annotation_and_model_timing.png', dpi=200)
    fig.savefig(output_dir/'annotation_and_model_timing.svg')
    plt.close(fig)
    lookup = {r['task_id']: r for r in speed['rows']}
    fields = ['task_id', 'characters', 'text_sha256', 'paired_mean_seconds', 'paired_sum_seconds', 'model_median_ms', 'tokens', 'windows']
    with (output_dir/'case_timing.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for case in timing['case_rows']:
            model = lookup[case['task_id']]
            if model['characters'] != case['characters'] or model['text_sha256'] != case['text_sha256']:
                raise ValueError('Timing join text mismatch')
            writer.writerow({**{k: case[k] for k in fields[:5]}, 'model_median_ms': model['milliseconds'],
                             'tokens': json.dumps(model['tokens_by_extractor']), 'windows': json.dumps(model['windows_by_extractor'])})
    with (output_dir/'annotation_timing.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(timing['annotation_rows'][0])); writer.writeheader()
        writer.writerows(timing['annotation_rows'])
    groups = {r['label']: r for r in speed['length_groups']}
    lines = ['# 标注记录耗时与模型预测速度分析', '',
        '输入为负责人指定的12份Label Studio导出。218行任务中36行是提交内容相同的重复容器；核对后保留182份病历、364次双人标注。所有记录有有效lead_time，未发现耗时版本冲突。原始导出及原文保持不变。', '',
        f"原文长度中位数{summary['length_median_chars']:.1f}字符，P95为{summary['length_p95_chars']:.2f}字符。单次记录耗时中位数{summary['annotation_median_seconds']:.2f}秒（{summary['annotation_median_seconds']/60:.2f}分钟），P95为{summary['annotation_p95_seconds']/60:.2f}分钟。", '',
        f"关系分析每例使用两位标注人的记录耗时均值，共{summary['paired_timed_cases']}例。Spearman ρ={summary['spearman_case_length_vs_paired_mean']:.3f}、Pearson r={summary['pearson_case_length_vs_paired_mean']:.3f}，显示本批较长病历通常记录耗时较高。这是描述性关联，文本复杂度、人员和平台计时方式可能共同影响结果，不能推出纯粹的字数因果效应。", '',
        f"保留{summary['annotation_under_10_seconds']}次不足10秒及{summary['annotation_over_1_hour']}次至少1小时记录。lead_time不能区分持续阅读、离开页面、跨次编辑或使用预标注等情况；导出没有经验证的纯人工/辅助工作模式标记，不能据此声称纯人工操作时间或节时倍率。", '',
        f"当前选中实体／病例组合模型在{speed['device']}上预热、权重常驻，182份完整原文各随机顺序测{speed['repetitions']}次。实际新加载路径与常驻路径已对27例核对实体、属性、关系和病例结论一致，类别概率差异≤1e-6。逐例3次中位耗时的全体P50={speed['summary']['p50_ms']:.2f}毫秒，P95={speed['summary']['p95_ms']:.2f}毫秒；本次串行推理计时折算{speed['summary']['serial_cases_per_second']:.2f}篇/秒。", '',
        '计时包含原文分词、各抽取器所有滑窗、GPU编码、解码、病例证据融合、候选补全和原文绑定。CUDA计时前后同步；首次权重加载、预热、哈希与磁盘I/O、HTTP、排队不计入。重复次数是计时复测，未当作新增病例。病例来源包含本批训练、验证与开发测试，仅测速度，不作为新的准确率验证。', '',
        '| 原文字符长度 | 病例数 | 双人平均记录耗时的组内中位数（分钟） | 模型组内中位数（毫秒） | 模型组内P95（毫秒） |',
        '|---|---:|---:|---:|---:|']
    fmt = lambda value: '—' if value is None else f'{value:.2f}'
    for row in timing['length_group_timing']:
        model = groups[row['label']]
        lines.append(f"| {row['label']} | {model['cases']} | {fmt(row['median_seconds']/60 if row['median_seconds'] is not None else None)} | {fmt(model['median_ms'])} | {fmt(model['p95_ms'])} |")
    lines += ['', '以上是本机单例串行预测成本，未与指定通用大模型配对实测，也未测持续并发、排队和日峰值。暂不估算支持医院数量、相同算力扩展倍数或人工替代比例。', '',
              '![分析图](annotation_and_model_timing.png)', '',
              '源数据、模型权重哈希、代码版本、未提交状态与实测验证见上游annotation_timing.json及benchmark_receipt.json；CSV不包含病历正文、姓名、电话或标注人身份。']
    (output_dir/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    receipt = {'stage': 'annotation_analysis', 'status': 'completed', 'created_at': datetime.now(timezone.utc).isoformat(),
               'inputs': {str(p.resolve()): digest(p) for p in (timing_path, speed_path)},
               'code_sha256': digest(Path(__file__)), 'cases_joined': len(lookup),
               'code_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
               'working_tree': subprocess.check_output(['git', 'status', '--porcelain'], text=True),
               'parameters': {'timing': str(timing_path.resolve()), 'speed': str(speed_path.resolve()), 'output_dir': str(output_dir.resolve())},
               'outputs': {p.name: digest(p) for p in output_dir.iterdir() if p.is_file()}}
    (output_dir/'report_receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('timing', 'speed', 'output-dir'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    render(args.timing, args.speed, args.output_dir)
    print('TIMING_REPORT_COMPLETE', args.output_dir)


if __name__ == '__main__':
    main()
