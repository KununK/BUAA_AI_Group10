"""Local Gradio interface: compare video predictions and answer clarifying questions."""
import argparse
from html import escape
import os
from pathlib import Path
import traceback

ROOT = Path(__file__).resolve().parents[2]
EMOTIONS = {'positive': '积极', 'negative': '消极', 'neutral': '中性'}


def result_card(prediction=None, trained=False, auxiliary=None, updated=False):
    title = '后训练模型' if trained else '原始模型'
    kicker = 'POST-TRAINED MODEL' if trained else 'ORIGINAL MODEL'
    body = '<div class="empty-result">分析结果将在这里显示</div>'
    if prediction:
        emotion = prediction['pred_emotion']
        uncertain = prediction['is_uncertain'] == 'yes'
        text = '仍需进一步确认' if uncertain and updated else '需要进一步确认' if uncertain else '当前判断较明确'
        body = (f'<div class="emotion-line"><span class="emotion {escape(emotion)}">'
                f'{EMOTIONS.get(emotion, escape(emotion))}</span>'
                f'<span class="emotion-code">{escape(emotion)}</span></div>'
                f'<div class="uncertainty {"yes" if uncertain else "no"}">'
                f'{"◌" if uncertain else "✓"} {text}</div>')
        if prediction.get('response'):
            body += '<div class="result-note">' + escape(prediction['response']) + '</div>'
        if auxiliary and not updated:
            visual = EMOTIONS.get(auxiliary.get('vision_emotion'), '—')
            other = EMOTIONS.get(auxiliary.get('other_emotion'), '—')
            body += f'<div class="result-note">画面情绪：{visual} · 另一模态：{other}</div>'
        if uncertain:
            body += ('<div class="result-question"><small>澄清问题</small>' +
                     escape(prediction['clarifying_question']) + '</div>')
        if updated:
            body += '<div class="result-note">已结合你的补充回答重新判断</div>'
    return (f'<div class="result-card {"trained" if trained else "baseline"}">'
            f'<div class="card-kicker">{kicker}</div><div class="card-name">{title}</div>{body}</div>')


def chat_messages(session):
    if not session:
        return []
    initial = session['initial_trained']['prediction']
    messages = []
    if initial['is_uncertain'] == 'yes':
        messages.append({'role': 'assistant', 'content': initial['clarifying_question']})
    for turn, update in zip(session['turns'], session['updates']):
        messages.append({'role': 'user', 'content': turn['answer']})
        prediction = update['prediction']
        summary = '结合你的补充，当前整体情绪判断为 **' + EMOTIONS[prediction['pred_emotion']] + '**。'
        if prediction['is_uncertain'] == 'yes':
            summary += '\n\n' + prediction['clarifying_question']
        else:
            summary += '本轮已完成确认。'
        messages.append({'role': 'assistant', 'content': summary})
    return messages


def build_app(memory_fraction=.45):
    import gradio as gr
    import torch
    from scripts.demo.engine import DemoEngine, SINGLE, MULTI, build_examples
    engine = DemoEngine(memory_fraction)
    examples = build_examples()
    by_key = {example['key']: example for example in examples}
    theme = gr.themes.Soft(primary_hue='violet', neutral_hue='slate',
                           font=['Inter', 'PingFang SC', 'Microsoft YaHei', 'sans-serif'],
                           font_mono=['Consolas', 'monospace'])
    css = Path(__file__).with_name('style.css').read_text()

    def reset_results():
        return (result_card(), result_card(trained=True), None, [],
                gr.update(value='', interactive=False), gr.update(interactive=False), None,
                gr.update(value=None, interactive=False), '准备好视频后，点击“开始对比分析”。')

    def invalidate():
        return ('选择示例后可在这里查看验证集标注。', *reset_results())

    def load_example(key):
        example = by_key.get(key)
        if not example:
            raise gr.Error('请先选择一个验证集示例。')
        ref = example['reference']
        reference = (f'**验证集标注** · 整体情绪：{EMOTIONS[ref["pred_emotion"]]} · '
            f'{"模态冲突" if ref["sample_type"] == "Conflict" else "模态一致"}\n\n'
            f'画面：{EMOTIONS[ref["vision_emotion"]]} · '
            f'{"台词" if example["protocol"] == "VT" else "音频"}：{EMOTIONS[ref["other_emotion"]]}')
        return (example['video'], example['text'], example['protocol'], reference, *reset_results())

    def rendered(session):
        current = session['current']
        can_answer = current['is_uncertain'] == 'yes' and len(session['turns']) < 5
        details = {'原始模型': session['baseline']['prediction'],
                   '后训练模型初始判断': session['initial_trained']['prediction'],
                   '后训练模型当前判断': current, '澄清记录': session['turns']}
        auxiliary = session['initial_trained'].get('auxiliary_prediction')
        status = '可以在下方回答后训练模型的澄清问题。' if can_answer else '分析完成，可更换视频继续体验。'
        if session['updates']:
            status = f'已完成 {len(session["updates"])} 轮澄清。' + status
        return (result_card(session['baseline']['prediction']),
                result_card(current, trained=True, auxiliary=auxiliary, updated=bool(session['updates'])),
                session, chat_messages(session), gr.update(value='', interactive=can_answer),
                gr.update(interactive=can_answer), details,
                gr.update(value=engine.export_path(session), interactive=True), status)

    def report_error(exc):
        traceback.print_exc()
        if isinstance(exc, torch.OutOfMemoryError):
            torch.cuda.empty_cache()
            raise gr.Error('当前显卡空闲显存不足，请在服务器上确认显存后重试。') from exc
        if isinstance(exc, (ValueError, RuntimeError)):
            raise gr.Error(str(exc)) from exc
        raise gr.Error('本次分析未完成，请重试；具体信息已记录在服务器日志中。') from exc

    def compare(video, text, protocol, scheme, progress=gr.Progress()):
        try:
            session = engine.compare(video, text, protocol, scheme,
                                     lambda value, desc: progress(value, desc=desc))
            return rendered(session)
        except Exception as exc:
            report_error(exc)

    def clarify(session, answer, video, text, protocol, scheme, progress=gr.Progress()):
        try:
            session = engine.clarify(session, answer, video, text, protocol, scheme,
                                     lambda value, desc: progress(value, desc=desc))
            return rendered(session)
        except Exception as exc:
            report_error(exc)

    with gr.Blocks(title='视频情感分析 · 交互 Demo', theme=theme, css=css,
                   analytics_enabled=False, delete_cache=(86400, 86400)) as demo:
        session = gr.State(value=None, time_to_live=3600)
        gr.HTML('<div class="hero"><div class="eyebrow">BUAA · MULTIMODAL EMOTION</div>'
                '<h1>理解情绪，<span class="accent">也保留疑问。</span></h1>'
                '<p>让画面、台词与语气共同参与判断。对比原始模型与后训练模型，'
                '在需要时通过一次澄清继续理解。</p>'
                '<div class="hero-tags"><span>视频情感分析</span><span>模态冲突识别</span>'
                '<span>交互澄清</span></div></div>')
        with gr.Row(equal_height=False):
            with gr.Column(scale=4, min_width=320, elem_id='input-panel'):
                gr.HTML('<div class="section-label"><b>01</b> 准备视频</div>')
                video = gr.Video(label='上传视频', sources=['upload'], format='mp4', height=240,
                                 show_download_button=False, show_share_button=False)
                with gr.Row(elem_id='example-row'):
                    example = gr.Dropdown(choices=[(e['title'], e['key']) for e in examples],
                                          label='也可以选择验证集示例', scale=3)
                    load = gr.Button('载入示例', scale=1, min_width=104)
                text = gr.Textbox(label='视频台词', lines=3, max_lines=6,
                                  placeholder='填写片段中的台词。画面—音频模式下可选填。')
                protocol = gr.Radio(choices=[('画面 + 台词', 'VT'), ('画面 + 音频', 'VA')],
                                    value='VT', label='冲突比较模式')
                scheme = gr.Radio(choices=[SINGLE, MULTI], value=SINGLE, label='后训练模型方案')
                gr.Markdown('整体情感结合画面与台词；冲突判断比较所选的两种模态。', elem_classes=['fine-print'])
                start = gr.Button('开始对比分析', variant='primary', elem_id='compare-button')
                clear = gr.Button('清空本次输入', variant='secondary', size='sm')
                with gr.Accordion('示例参考标注', open=False):
                    reference = gr.Markdown('选择示例后可在这里查看验证集标注。', elem_id='reference')
                gr.HTML('<div class="fine-print">建议使用 1–15 秒片段，最长 60 秒。'
                        '视频与结果在本机处理。</div>')
            with gr.Column(scale=7, min_width=360):
                gr.HTML('<div class="section-label"><b>02</b> 对比模型判断</div>')
                with gr.Row(equal_height=True, elem_id='result-grid'):
                    baseline = gr.HTML(result_card())
                    trained = gr.HTML(result_card(trained=True))
                status = gr.Markdown('准备好视频后，点击“开始对比分析”。', elem_id='status-line')
                with gr.Column(elem_id='dialogue-panel'):
                    gr.HTML('<div class="section-label"><b>03</b> 补充你的感受</div>')
                    chat = gr.Chatbot(type='messages', label='澄清对话', height=210, elem_id='dialogue',
                                      placeholder='后训练模型需要确认时，会在这里向你提问。',
                                      show_label=False, sanitize_html=True, allow_tags=False)
                    answer = gr.Textbox(label='你的回答', placeholder='补充说话时的感受、语气或当时的意思…',
                                        lines=2, interactive=False)
                    send = gr.Button('提交回答并更新判断', interactive=False, elem_id='followup-button')
                with gr.Accordion('查看结构化结果', open=False):
                    details = gr.JSON(label='本次结果', value=None)
                download = gr.DownloadButton('导出本次分析记录', interactive=False, size='sm')
                gr.HTML('<div class="fine-print">澄清后，模型会结合原视频和你的回答重新判断。'
                        '结果用于课程演示。</div>')
        result_outputs = [baseline, trained, session, chat, answer, send, details, download, status]
        start.click(compare, [video, text, protocol, scheme], result_outputs,
                    api_name='compare', concurrency_limit=1, concurrency_id='gpu', show_progress='minimal')
        send.click(clarify, [session, answer, video, text, protocol, scheme], result_outputs,
                   api_name='clarify', concurrency_limit=1, concurrency_id='gpu', show_progress='minimal')
        answer.submit(clarify, [session, answer, video, text, protocol, scheme], result_outputs,
                      api_name=False, concurrency_limit=1, concurrency_id='gpu', show_progress='minimal')
        load.click(load_example, [example], [video, text, protocol, reference, *result_outputs],
                   api_name='load_example', queue=False)
        for component in (text, protocol, scheme):
            component.input(invalidate, outputs=[reference, *result_outputs], queue=False, api_name=False)
        video.upload(invalidate, outputs=[reference, *result_outputs], queue=False, api_name=False)
        video.clear(invalidate, outputs=[reference, *result_outputs], queue=False, api_name=False)
        clear.click(lambda: (None, '', 'VT', SINGLE, *invalidate()),
                    outputs=[video, text, protocol, scheme, reference, *result_outputs],
                    queue=False, api_name=False)
    demo.queue(default_concurrency_limit=1, max_size=8)
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=7860)
    parser.add_argument('--memory-fraction', type=float, default=.45)
    args = parser.parse_args()
    if not 0 < args.memory_fraction <= 1:
        parser.error('--memory-fraction must be in (0, 1]')
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
    os.environ['GRADIO_ANALYTICS_ENABLED'] = 'False'
    os.environ['GRADIO_TEMP_DIR'] = str(ROOT / 'outputs/demo/cache')
    # Local requests should not use the workstation's external HTTP proxy.
    bypass = os.environ.get('NO_PROXY', os.environ.get('no_proxy', ''))
    os.environ['NO_PROXY'] = ','.join(filter(None, [bypass, '127.0.0.1', 'localhost', '::1']))
    demo = build_app(args.memory_fraction)
    demo.launch(server_name=args.host, server_port=args.port, share=False, show_api=False,
                max_file_size='128mb', show_error=True, ssr_mode=False,
                allowed_paths=[str(ROOT / 'outputs/demo/examples')],
                blocked_paths=[str(ROOT / '.git'), str(ROOT / '.venv'), str(ROOT / 'LlamaFactory'),
                               str(ROOT / 'Dataset'), str(ROOT / 'outputs/test_submissions_20261026')])


if __name__ == '__main__':
    main()
