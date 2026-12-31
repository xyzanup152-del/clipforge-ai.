import os, re, json, uuid, shutil, subprocess, asyncio
from pathlib import Path
from urllib.parse import urlparse
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from groq import Groq
import yt_dlp

ROOT = Path(__file__).parent
DATA = Path(os.getenv('CLIPFORGE_DATA', '/tmp/clipforge-ai'))
DATA.mkdir(parents=True, exist_ok=True)
JOBS = {}
app = FastAPI(title='CLIPFORGE AI', version='1.0.0')

@app.get("/api/diagnostics")
def diagnostics():
    import importlib.metadata
    import shutil

    try:
        ytdlp_version = importlib.metadata.version("yt-dlp")
    except Exception as e:
        ytdlp_version = str(e)

    try:
        ejs_version = importlib.metadata.version("yt-dlp-ejs")
    except Exception as e:
        ejs_version = "Not installed: " + str(e)

    return {
        "yt_dlp_version": ytdlp_version,
        "yt_dlp_ejs": ejs_version,
        "deno_available": shutil.which("deno") is not None,
        "deno_path": shutil.which("deno"),
        "ffmpeg_available": shutil.which("ffmpeg") is not None
    }
    
app.mount('/media', StaticFiles(directory=str(DATA)), name='media')
app.mount('/static', StaticFiles(directory=str(ROOT / 'static')), name='static')

class AnalyzeRequest(BaseModel):
    url: str
    duration: int = Field(default=30, ge=10, le=180)

class RenderRequest(BaseModel):
    job_id: str
    clip_id: str
    aspect_ratio: str = '9:16'
    resolution: str = '1080p'
    captions: bool = True

class CaptionRequest(BaseModel):
    topic: str
    style: str = 'viral'


def groq_client():
    key = os.getenv('GROQ_API_KEY')
    if not key:
        raise HTTPException(503, 'AI is not configured yet. Add GROQ_API_KEY to your backend environment variables.')
    return Groq(api_key=key)


def run(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode:
        raise RuntimeError(p.stderr[-2500:] or 'Media processing failed')
    return p.stdout


def validate_youtube(url):
    try:
        u = urlparse(url.strip())
        host = (u.hostname or '').lower()
        allowed = {'youtube.com', 'www.youtube.com', 'm.youtube.com', 'youtu.be', 'www.youtu.be'}
        if u.scheme not in ('http', 'https') or host not in allowed:
            return False
        if host.endswith('youtu.be'):
            return bool(u.path.strip('/'))
        return bool(u.path == '/watch' and u.query) or u.path.startswith(('/shorts/', '/live/', '/embed/'))
    except Exception:
        return False


def transcribe_audio(client, audio_path, folder):
    # Groq's transcription upload has a file-size limit; split into short chunks.
    chunk_seconds = 480
    pattern = folder / 'audio_%03d.mp3'
    run(['ffmpeg', '-y', '-i', str(audio_path), '-f', 'segment', '-segment_time', str(chunk_seconds),
         '-vn', '-ac', '1', '-ar', '16000', '-b:a', '48k', str(pattern)])
    files = sorted(folder.glob('audio_*.mp3'))
    all_segments, full_text = [], []
    for i, path in enumerate(files):
        with path.open('rb') as f:
            result = client.audio.transcriptions.create(
                file=(path.name, f.read()), model='whisper-large-v3-turbo',
                response_format='verbose_json', timestamp_granularities=['segment']
            )
        offset = i * chunk_seconds
        text_part = getattr(result, 'text', '') or ''
        full_text.append(text_part)
        for seg in (getattr(result, 'segments', None) or []):
            all_segments.append({
                'start': round(float(getattr(seg, 'start', 0)) + offset, 2),
                'end': round(float(getattr(seg, 'end', 0)) + offset, 2),
                'text': str(getattr(seg, 'text', '')).strip()
            })
        path.unlink(missing_ok=True)
    return ' '.join(full_text).strip(), all_segments


def fallback_clips(segments, duration, video_duration):
    if not segments:
        return []
    ranked = []
    keywords = ['wow', 'crazy', 'important', 'secret', 'never', 'best', 'mistake', 'amazing', 'why', 'how', 'finally', 'insane', 'but', 'because', 'actually']
    step = max(1, len(segments) // 35)
    for i in range(0, len(segments), step):
        start = max(0, segments[i]['start'] - 2)
        end = min(video_duration, start + duration)
        chosen = [s for s in segments if s['start'] < end and s['end'] > start]
        text = ' '.join(s['text'] for s in chosen).strip()
        if len(text) < 30 or end - start < duration * .55:
            continue
        score = min(92, 55 + sum(1 for k in keywords if k in text.lower()) * 4 + min(12, len(text) // 100))
        ranked.append({'start': round(start, 1), 'end': round(end, 1), 'score': score, 'title': 'Interesting moment', 'reason': 'Strong spoken content and a clear standalone idea.', 'transcript': text[:500]})
    ranked.sort(key=lambda x: x['score'], reverse=True)
    out, used = [], []
    for c in ranked:
        if all(abs(c['start'] - x) > duration * .65 for x in used):
            out.append(c); used.append(c['start'])
        if len(out) == 8: break
    return out


def select_moments(client, transcript, segments, duration, video_duration):
    compact = '\n'.join(f"{s['start']:.1f}-{s['end']:.1f}: {s['text']}" for s in segments)
    prompt = f'''You are an expert short-form video editor. Find up to 8 distinct, genuinely compelling standalone moments in this transcript. Prefer strong hooks, surprising insights, funny/reaction moments, emotional beats, useful tips, clear opinions, and satisfying payoffs. Do not invent events or claim visual actions that are not in the transcript. Each clip should be about {duration} seconds (acceptable {max(8,duration-8)} to {duration+8} seconds), fit within video duration {video_duration:.1f}s, and have enough context to make sense. Avoid overlapping moments. Return ONLY valid JSON: {{"clips":[{{"start":12.0,"end":42.0,"title":"Short title","score":93,"reason":"Why it may hold attention","transcript":"Exact short excerpt"}}]}}. Score 0-100.\nTRANSCRIPT WITH TIMESTAMPS:\n{compact[:48000]}'''
    try:
        response = client.chat.completions.create(model='llama-3.3-70b-versatile', messages=[{'role':'user','content':prompt}], temperature=0.25, response_format={'type':'json_object'})
        data = json.loads(response.choices[0].message.content or '{}')
        clips = []
        for i, c in enumerate(data.get('clips', [])[:8]):
            start = max(0, float(c.get('start', 0)))
            end = min(video_duration, float(c.get('end', start + duration)))
            if end <= start or end-start < 8: continue
            clips.append({'id': f'c{i+1}', 'start': round(start,1), 'end': round(end,1), 'score': max(0,min(100,int(c.get('score',70)))), 'title': str(c.get('title','Highlight'))[:90], 'reason': str(c.get('reason','Interesting moment'))[:260], 'transcript': str(c.get('transcript',''))[:600]})
        if clips: return clips
    except Exception:
        pass
    return [{**c, 'id': f'c{i+1}'} for i,c in enumerate(fallback_clips(segments,duration,video_duration))]


@app.get('/api/health')
def health():
    return {'ok': True, 'ai_configured': bool(os.getenv('GROQ_API_KEY'))}

@app.post('/api/analyze')
def analyze(req: AnalyzeRequest):
    if not validate_youtube(req.url):
        raise HTTPException(400, 'Please enter a valid public YouTube video URL. Playlists and other websites are not supported.')
    job_id = uuid.uuid4().hex[:12]
    folder = DATA / job_id
    folder.mkdir(parents=True, exist_ok=True)
    video_path = folder / 'source.mp4'
    try:
        opts = {'outtmpl': str(video_path), 'format': 'bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/b', 'merge_output_format':'mp4', 'noplaylist':True, 'quiet':True, 'no_warnings':True, 'socket_timeout':25, 'retries':2, 'max_filesize': 1024*1024*1024}
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(req.url, download=True)
            if info.get('is_live') or info.get('live_status') == 'is_live': raise RuntimeError('Live streams cannot be analyzed. Try a completed video.')
            duration = float(info.get('duration') or 0)
            if duration <= 0 or duration > 3*60*60: raise RuntimeError('Video must be between a few seconds and 3 hours long.')
            title = info.get('title') or 'YouTube video'
            thumb = info.get('thumbnail')
        if not video_path.exists():
            matches = list(folder.glob('source.*'))
            if not matches: raise RuntimeError('Could not prepare the video file.')
            video_path = matches[0]
        audio_path = folder / 'audio_full.mp3'
        run(['ffmpeg','-y','-i',str(video_path),'-vn','-ac','1','-ar','16000','-b:a','48k',str(audio_path)])
        client = groq_client()
        transcript, segments = transcribe_audio(client, audio_path, folder)
        if not segments: raise RuntimeError('No speech transcript was detected. This version needs spoken audio to find moments.')
        clips = select_moments(client, transcript, segments, req.duration, duration)
        if not clips: raise RuntimeError('The AI could not find enough clear moments. Try a longer video or another clip duration.')
        JOBS[job_id] = {'folder':str(folder),'video':str(video_path),'title':title,'duration':duration,'segments':segments,'clips':clips}
        return {'job_id':job_id,'title':title,'thumbnail':thumb,'duration':duration,'clips':clips,'transcript_preview':transcript[:900]}
    except HTTPException:
        shutil.rmtree(folder, ignore_errors=True); raise
    except Exception as e:
        shutil.rmtree(folder, ignore_errors=True)
        msg = str(e)
        if 'Private video' in msg or 'Sign in' in msg: msg = 'This video is private, age-restricted or requires sign-in. Try a public video you have permission to edit.'
        raise HTTPException(422, msg[:500])

@app.post('/api/render')
def render(req: RenderRequest):
    job = JOBS.get(req.job_id)
    if not job: raise HTTPException(404, 'Analysis session expired. Please analyze the video again.')
    clip = next((c for c in job['clips'] if c['id'] == req.clip_id), None)
    if not clip: raise HTTPException(404, 'Clip not found.')
    if req.aspect_ratio not in ('9:16','16:9','1:1'): raise HTTPException(400,'Unsupported aspect ratio.')
    if req.resolution not in ('360p','480p','720p','1080p','1440p','2160p'): raise HTTPException(400,'Unsupported resolution.')
    heights = {'360p':360,'480p':480,'720p':720,'1080p':1080,'1440p':1440,'2160p':2160}
    h = heights[req.resolution]
    if req.aspect_ratio == '16:9': w = round(h*16/9); out_h=h
    elif req.aspect_ratio == '9:16': w=h; out_h=round(h*16/9)
    else: w=h; out_h=h
    folder=Path(job['folder']); out=folder/f"{req.clip_id}_{req.aspect_ratio.replace(':','x')}_{req.resolution}.mp4"
    start,end=clip['start'],clip['end']
    filters=[f"scale={w}:{out_h}:force_original_aspect_ratio=increase",f"crop={w}:{out_h}"]
    if req.captions:
        lines=[]
        for s in job['segments']:
            a=max(start,s['start']); b=min(end,s['end'])
            if b>a and s['text']:
                def stamp(x):
                    ms=int(max(0,x-start)*1000); return f"{ms//3600000:02}:{(ms//60000)%60:02}:{(ms//1000)%60:02},{ms%1000:03}"
                lines.append(f"{len(lines)+1}\n{stamp(a)} --> {stamp(b)}\n{s['text']}\n")
        srt=folder/f'{req.clip_id}.srt'; srt.write_text('\n'.join(lines),encoding='utf-8')
        escaped=str(srt).replace('\\','/').replace(':','\\:').replace("'","\\'")
        filters.append(f"subtitles='{escaped}':force_style='FontName=Arial,FontSize=22,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BorderStyle=1,Outline=2,Shadow=1,Alignment=2,MarginV=65'")
    try:
        run(['ffmpeg','-y','-ss',str(start),'-i',job['video'],'-t',str(end-start),'-vf',','.join(filters),'-c:v','libx264','-preset','veryfast','-crf','21','-c:a','aac','-b:a','128k','-movflags','+faststart',str(out)])
    except Exception as e: raise HTTPException(500,'Rendering failed: '+str(e)[-350:])
    return {'url':f'/media/{req.job_id}/{out.name}','filename':out.name,'width':w,'height':out_h}

@app.post('/api/captions')
def captions(req: CaptionRequest):
    client=groq_client()
    prompt=f'''Create a social media caption package for this video moment/topic: {req.topic[:1200]}. Style: {req.style}. Return JSON only with keys: hooks (3 short opening hooks), captions (3 ready-to-post captions), hashtags (10 relevant hashtags), title (one short title), description (one short description). Make them natural, specific, not misleading, no fake claims, no generic spam.''' 
    try:
        r=client.chat.completions.create(model='llama-3.3-70b-versatile',messages=[{'role':'user','content':prompt}],temperature=.7,response_format={'type':'json_object'})
        return json.loads(r.choices[0].message.content or '{}')
    except Exception as e: raise HTTPException(502,'Caption generation failed: '+str(e)[:250])

@app.get('/')
def home(): return FileResponse(ROOT/'static'/'index.html')
