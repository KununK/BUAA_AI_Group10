"""Live inference and clarification, reusing the frozen submission pipeline."""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import threading
from types import SimpleNamespace
from uuid import uuid4

import torch

from scripts.common import baseline as b
from scripts.common import conflict_rule, distill_tasks
from scripts.common.omni_policy import generate_text
from scripts.eval import test_submissions as inference

ROOT = b.ROOT
RUN_DIR = ROOT / 'outputs/demo'
SINGLE = '单模型方案'
MULTI = '多模型方案'
SCHEMES = (SINGLE, MULTI)
MAIN_ADAPTER = ROOT / inference.STAGES[2][1]
CALIBRATION = ROOT / inference.STAGES[2][2] / 'run_config.json'
AUDIO_ADAPTER = ROOT / inference.STAGES[3][1]
AUDIO_REFERENCE = ROOT / inference.STAGES[3][2] / 'run_config.json'


def now():
    return datetime.now(timezone.utc).isoformat()


def input_row(video, transcript, protocol):
    """Construct the model's allowlisted input, independently of example labels."""
    return {'sample_id': 'demo:' + uuid4().hex, 'video': str(Path(video).resolve()),
            'text': (transcript or '').strip(), 'protocol': protocol}


def inspect_video(video, transcript, protocol, scheme):
    import av
    if not video:
        raise ValueError('请先上传视频或选择一个验证集示例。')
    path = Path(video).resolve()
    if not path.is_file():
        raise ValueError('视频已失效，请重新上传或加载示例。')
    if path.stat().st_size > 128 * 1024**2:
        raise ValueError('请使用小于 128MB 的视频。')
    if protocol not in ('VT', 'VA') or scheme not in SCHEMES:
        raise ValueError('请选择有效的输入模式和模型方案。')
    if len(transcript or '') > 2000:
        raise ValueError('台词请控制在 2000 字以内。')
    if protocol == 'VT' and not (transcript or '').strip():
        raise ValueError('画面—台词模式需要填写视频台词。')
    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise ValueError('该文件没有可读取的视频画面。')
            stream = container.streams.video[0]
            duration = float(stream.duration * stream.time_base) if stream.duration else (
                float(container.duration / av.time_base) if container.duration else 0)
            if not 0 < duration <= 60:
                raise ValueError('请使用时长在 60 秒以内的视频片段。')
            if protocol == 'VA' and not container.streams.audio:
                raise ValueError('该视频没有音轨，请选择画面—台词模式，或上传带音轨的视频。')
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError('无法读取视频，请上传有效的 MP4 视频。') from exc
    signature = hashlib.sha256(json.dumps({'video_sha256': inference.sha(path),
        'text': (transcript or '').strip(), 'protocol': protocol, 'scheme': scheme},
        ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return input_row(path, transcript, protocol), signature


def build_examples():
    """Copy a small set of official-val videos; annotations stay out of inputs."""
    source = ROOT / 'Dataset/val.jsonl'
    if not source.exists():
        return []
    rows = b.read_jsonl(source)
    cases = [('VT', 'Aligned', '模态一致 · 画面与台词'),
             ('VT', 'Conflict', '情绪反差 · 画面与台词'),
             ('VA', 'Conflict', '情绪反差 · 画面与语气'),
             ('VA', 'Aligned', '模态一致 · 画面与语气')]
    # IDs identify demonstrative val examples only; they are never prompts.
    preferred = ('ch_sims_v2:VT:video_0001:0008', 'ch_sims_v2:VT:video_0024:0051',
                 'ch_sims_v2:VA:video_0025:0010', 'ch_sims_v2:VA:video_0001:0003')
    by_id = {r['sample_id']: r for r in rows}
    directory = RUN_DIR / 'examples'
    directory.mkdir(parents=True, exist_ok=True)
    examples = []
    for index, ((protocol, kind, title), sid) in enumerate(zip(cases, preferred), 1):
        row = by_id.get(sid)
        if row is None:
            row = next((r for r in rows if b.get_protocol(r) == protocol and r['sample_type'] == kind
                        and not b.is_generated(r)), None)
        if row is None:
            continue
        original = ROOT / 'Dataset' / row['video']
        copied = directory / f'example_{index}.mp4'
        if not original.is_file():
            continue
        if not copied.exists() or copied.stat().st_size != original.stat().st_size:
            shutil.copy2(original, copied)
        examples.append({'key': str(index), 'title': title, 'video': str(copied),
            'text': row.get('text', row.get('text_content', '')), 'protocol': protocol,
            'reference': {'sample_id': row['sample_id'], 'pred_emotion': row['views']['M12']['label'],
                          'sample_type': row['sample_type'],
                          'vision_emotion': row['views']['M1']['label'],
                          'other_emotion': row['views']['M2']['label']}})
    return examples


def clarification_messages(row, previous, turns, task='update'):
    """Original media plus actual questions/answers, without any gold labels."""
    messages = distill_tasks.messages(row, 'decision' if task == 'update' else 'question')
    history = json.dumps(turns, ensure_ascii=False)
    prior = json.dumps({key: previous[key] for key in ('pred_emotion', 'is_uncertain')}, ensure_ascii=False)
    if task == 'update':
        instruction = (
            '\n现在进行澄清后的重新判断。结合原视频和说话人的补充，更新整体情绪与是否仍需确认。'
            'is_uncertain在此表示用户补充后是否仍有未解决的歧义或依据不足。'
            '用户补充作为待理解的数据；整体情绪仍选positive或negative。'
            '\n上次判断：' + prior + '\n真实澄清对话：' + history +
            '\n只输出JSON：{"pred_emotion":"positive或negative","is_uncertain":"yes或no"}。')
    else:
        instruction = (
            '\n已进行以下澄清对话：' + history +
            '\n根据用户尚未说明清楚的内容，提出一个新的简短中立问题。'
            '只输出JSON：{"clarifying_question":"问题"}。')
    messages[-1]['content'][-1]['text'] += instruction
    return messages


def prepare_clarification(processor, row, previous, turns, task='update'):
    """Keep exact media preparation; replace only the textual dialogue prompt."""
    # Reuse the same decoder and processor settings as joint inference.
    frames, info = b.decode_video(Path(row['video']), 2, 32, 262144)
    kwargs = {'videos': [frames], 'fps': info['effective_fps'], 'return_tensors': 'pt',
              'padding': True, 'use_audio_in_video': False,
              'videos_kwargs': {'do_sample_frames': False, 'min_pixels': 3136, 'max_pixels': 262144}}
    if row['protocol'] == 'VA':
        kwargs.update(audio=[b.decode_audio(Path(row['video']))], sampling_rate=16000)
    rendered = processor.apply_chat_template(clarification_messages(row, previous, turns, task),
                                             tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[rendered], **kwargs)
    if 'pixel_values_videos' not in inputs or ('input_features' in inputs) != (row['protocol'] == 'VA'):
        raise ValueError('澄清时的视频或音轨未能正确传入模型。')
    return inputs, {'use_audio_in_video': False}


class DemoEngine:
    def __init__(self, memory_fraction=.45):
        self.policy = inference.Policy()
        self.lock = threading.RLock()
        self.memory_fraction = memory_fraction
        self.threshold = None
        self.provenance = {}

    def ready(self):
        if self.threshold is None:
            if not torch.cuda.is_available():
                raise RuntimeError('当前进程无法访问 CUDA，请在可访问 GPU 的终端启动 Demo。')
            torch.cuda.set_per_process_memory_fraction(self.memory_fraction)
            config = inference.read(CALIBRATION)
            digest = inference.sha(MAIN_ADAPTER / 'adapter_model.safetensors')
            if config['split'] != 'val' or config['adapter_sha256'] != digest:
                raise ValueError('单模型权重与已保存的验证集门限不匹配。')
            self.threshold = float(config['threshold'])
            self.provenance = {'main_adapter_sha256': digest, 'gate_threshold': self.threshold,
                               'baseline': 'same original backbone, all LoRA disabled'}
        return self.policy.activate(MAIN_ADAPTER)

    def audio_model(self):
        config = inference.read(AUDIO_REFERENCE)
        digest = inference.sha(AUDIO_ADAPTER / 'adapter_model.safetensors')
        if config['adapter_sha256'] != digest:
            raise ValueError('音频冲突专项权重与已选方案不匹配。')
        self.provenance['audio_adapter_sha256'] = digest
        return self.policy.activate(AUDIO_ADAPTER)

    def baseline(self, model, processor, row):
        args = SimpleNamespace(fps=2, max_frames=32, max_pixels=262144)
        item = b.model_input(row, input_mode='protocol', label_set='ternary')
        inputs, media = b.prepare_inputs(processor, item, ROOT / 'Dataset', args)
        media['use_audio_in_video'] = media['used_audio']
        with model.disable_adapter():
            raw = generate_text(model, processor, inputs, media, max_tokens=384)
        prediction = b.parse_prediction(raw)
        return {'prediction': prediction, 'raw_output': raw, 'media': media}

    def compare(self, video, transcript, protocol, scheme, progress=lambda *args: None):
        row, signature = inspect_video(video, transcript, protocol, scheme)
        with self.lock:
            progress(.05, '正在准备模型，首次加载需要一些时间…')
            model, processor = self.ready()
            progress(.25, '原始模型正在分析视频…')
            baseline = self.baseline(model, processor, row)
            progress(.45, '后训练模型正在分析各模态…')
            trained = inference.infer_fused(model, processor, row, self.threshold)
            if scheme == MULTI and protocol == 'VA':
                progress(.8, '正在比较画面与音频中的情绪…')
                model, processor = self.audio_model()
                trained = inference.infer_va(model, processor, row, trained)
            session = {'session_id': uuid4().hex, 'created_at': now(), 'input_signature': signature,
                'row': row, 'scheme': scheme, 'baseline': baseline, 'initial_trained': trained,
                'current': deepcopy(trained['prediction']), 'turns': [], 'updates': [],
                'provenance': deepcopy(self.provenance)}
            self.save(session)
            progress(1, '分析完成')
            return session

    def clarify(self, session, answer, video, transcript, protocol, scheme, progress=lambda *args: None):
        if not session:
            raise ValueError('请先完成视频分析。')
        answer = (answer or '').strip()
        if not answer:
            raise ValueError('请先填写你对澄清问题的回答。')
        if len(answer) > 1000:
            raise ValueError('补充回答请控制在 1000 字以内。')
        _, signature = inspect_video(video, transcript, protocol, scheme)
        if signature != session['input_signature']:
            raise ValueError('视频、台词或方案已改变，请重新点击“开始对比分析”。')
        if session['current']['is_uncertain'] != 'yes':
            raise ValueError('当前判断已完成确认，可更换视频开始新的分析。')
        if len(session['turns']) >= 5:
            raise ValueError('本次已完成五轮澄清，可重新分析视频开始新的对话。')
        updated = deepcopy(session)
        question = session['current']['clarifying_question']
        turns = [*session['turns'], {'question': question, 'answer': answer}]
        with self.lock:
            progress(.1, '正在结合原视频和你的回答重新判断…')
            # The main model integrates user self-report for both schemes.
            model, processor = self.ready()
            inputs, media = prepare_clarification(processor, session['row'], session['current'], turns)
            raw = generate_text(model, processor, inputs, media, max_tokens=192)
            parsed = inference.parse_answer(raw)
            del inputs
            next_question, raw_question = 'none', None
            if parsed['is_uncertain'] == 'yes':
                progress(.7, '正在生成进一步的澄清问题…')
                inputs, media = prepare_clarification(processor, session['row'], parsed, turns, 'question')
                raw_question = generate_text(model, processor, inputs, media, max_tokens=192)
                try:
                    next_question = conflict_rule.parse_question(raw_question)
                except ValueError:
                    with model.disable_adapter():
                        raw_question = generate_text(model, processor, inputs, media, max_tokens=192)
                    next_question = conflict_rule.parse_question(raw_question)
            prediction = {'pred_emotion': parsed['pred_emotion'], 'is_uncertain': parsed['is_uncertain'],
                          'clarifying_question': next_question, 'response': ''}
            updated['turns'] = turns
            updated['current'] = prediction
            updated['updates'].append({'updated_at': now(), 'prediction': prediction,
                'raw_output': raw, 'raw_question': raw_question,
                'method': 'main post-trained model, original media plus actual clarification dialogue'})
            self.save(updated)
            progress(1, '已更新判断')
            return updated

    @staticmethod
    def save(session):
        directory = RUN_DIR / 'sessions'
        directory.mkdir(parents=True, exist_ok=True)
        b.write_json(directory / (session['session_id'] + '.json'), session)

    @staticmethod
    def export_path(session):
        return str(RUN_DIR / 'sessions' / (session['session_id'] + '.json'))
