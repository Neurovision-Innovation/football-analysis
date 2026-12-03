"""Generate the synthetic browser demo. Requires ffmpeg on PATH."""
import json
import math
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "fixtures"
WIDTH, HEIGHT, SECONDS, FPS = 640, 384, 10, 20
PITCH = (105, 68)
ACTORS = {
    "a6": {"team":"a","shirt":6,"label":"A6"},
    "a8": {"team":"a","shirt":8,"label":"A8"},
    "a10": {"team":"a","shirt":10,"label":"A10"},
    "b4": {"team":"b","shirt":4,"label":"B4"},
    "b5": {"team":"b","shirt":5,"label":"B5"},
    "b7": {"team":"b","shirt":7,"label":"B7"},
}
TEAMS = [{"id":"a","name":"North FC","color":"#101923"},
         {"id":"b","name":"South FC","color":"#f9d45f"}]


def pixel(point):
    x,y = point
    return [int(26 + x * 5.6), int(22 + y * 5)]


def positions(t):
    return {"a6":(20+2.6*t,19+t), "a8":(30+2.8*t,33-.5*t),
            "a10":(42+1.6*t,48-.6*t), "b4":(66-.55*t,15+.6*t),
            "b5":(69-.6*t,33+.7*t),"b7":(65-.55*t,49+.8*t)}


def measures(t):
    current = positions(t)
    earlier = positions(t-.05)
    players = {actor: {"pitch":list(point),"image":pixel(point),
                       "speed":round(math.dist(point, earlier[actor])/.05*3.6,1)}
               for actor,point in current.items()}
    progress = max(0,min(1,(t-3.1)/.8))
    ball = [(1-progress)*(current["a8"][0]+1)+progress*(current["a10"][0]+1),
            (1-progress)*current["a8"][1]+progress*current["a10"][1]]
    return players, {"pitch":ball,"image":pixel(ball),"status":"synthetic"}


def rectangle(frame,x,y,w,h,color):
    rgb = bytes(color) * w
    for row in range(y,y+h):
        i = (row*WIDTH+x)*3
        frame[i:i+len(rgb)] = rgb


def base_frame():
    image = bytearray(bytes((18,30,30)) * (WIDTH * HEIGHT))
    for n in range(12):
        rectangle(image,26+n*49,22,49,340,(42,92+8*(n%2),68+5*(n%2)))
    white=(210,235,222)
    for x,y,w,h in [(26,22,589,2),(26,360,589,2),(26,22,2,340),(613,22,2,340),(320,22,2,340)]:
        rectangle(image,x,y,w,h,white)
    for degree in range(0,360,2):
        angle=math.radians(degree)
        x,y=pixel((52.5+9.15*math.cos(angle),34+9.15*math.sin(angle)))
        rectangle(image,x,y,2,2,white)
    return image


def cue(id,kind,label,start,end,**extra):
    return {"id":id,"kind":kind,"label":label,"start":start,"end":end,**extra}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    canvas=base_frame()
    observations=[]
    command=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{WIDTH}x{HEIGHT}",
             "-r",str(FPS),"-i","-","-c:v","libx264","-preset","fast","-crf","25","-pix_fmt","yuv420p",
             "-movflags","+faststart",str(OUT/"synthetic.mp4")]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as encoder:
        for i in range(SECONDS*FPS):
            players,ball=measures(i/FPS)
            frame=canvas.copy()
            for actor,p in players.items():
                x,y=p["image"]
                color=(22,36,45) if actor.startswith("a") else (250,212,92)
                rectangle(frame,x-4,y-8,8,7,color)
                rectangle(frame,x-3,y-10,6,2,(246,220,193))
            x,y=ball["image"]
            rectangle(frame,x-2,y-2,4,4,(250,250,250))
            encoder.stdin.write(frame)
            if i%2==0:
                observations.append({"t":i*1000//FPS,"shot":0,"players":players,"ball":ball,
                    "footprint":[[0,0],[105,0],[105,68],[0,68]],
                    "projection":{"image":[5.6,0,26,0,5,22,0,0,1],
                                  "pitch":[1/5.6,0,-26/5.6,0,.2,-4.4,0,0,1]}})
        encoder.stdin.close()
        if encoder.wait(): raise SystemExit("Synthetic video encoding failed")
    data={"schema":"neurovision.football-timeline","version":2,
          "title":"North FC vs South FC","coverage":"Synthetic teaching example. All tracks and metrics are simulated.",
          "source":{"size":[WIDTH,HEIGHT],"offset":0},"pitch":list(PITCH),"teams":TEAMS,"actors":ACTORS,
          "segments":[{"id":"synthetic","title":"Build-up and final pass","start":0,"end":SECONDS*1000,
                       "frames":observations,"cues":[
              cue("build","phase","Build-up",0,3000),
              cue("lane","lane","Inside passing option",600,3000,geometry={"pitch":[{"actor":"a8"},{"actor":"a10"}]}),
              cue("progress","phase","Progression",3000,7000),
              cue("pass","pass","Pass into space",3100,4000,geometry={"pitch":[{"actor":"a8"},{"actor":"a10"}]}),
              cue("space","space","Open lane",4300,6900,geometry={"pitch":[[49,29],[69,30],[71,44],[51,44]]}),
              cue("block","defence","Defensive line",4800,8900,geometry={"pitch":[{"actor":"b4"},{"actor":"b5"},{"actor":"b7"}]}),
              cue("attack","phase","Final-third attack",7000,10000),
          ]}]}
    (OUT/"synthetic.json").write_text(json.dumps(data,separators=(",",":"))+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
