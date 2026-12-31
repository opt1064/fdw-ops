"""Offline Spark viewer for the plant simulation recordings. Never launches the simulator."""
import sys
from pathlib import Path
import gi
gi.require_version('Gst','1.0')
gi.require_version('Gtk','3.0')
from gi.repository import Gst,Gtk,Gdk,GLib
Gst.init(None)
base=Path(__file__).resolve().parent
if (base/'media'/'FDW_Buffer.webm').exists():base=base/'media'
files=[base/'FDW_Buffer.webm']
assert all(f.is_file() for f in files)
player=Gst.ElementFactory.make('playbin','fdw')
sink=Gst.ElementFactory.make('gtksink','view')
player.set_property('video-sink',sink)
player.set_property('audio-sink',Gst.ElementFactory.make('fakesink',None))
w=Gtk.Window(title="FDW-OPS   |   Isaac Sim   ·   판재 12장 재용접 회송·공급 버퍼 최적화 · 전체 기록")
w.set_position(Gtk.WindowPosition.CENTER)
screen=Gdk.Display.get_default().get_primary_monitor().get_workarea()
width=int(min(2400,screen.width*.90,screen.height*1.47))
w.set_default_size(width,round(width*9/16)+55)
w.connect('destroy',lambda *_:Gtk.main_quit())
box=Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
w.add(box)
bar=Gtk.Box(spacing=12,margin=8)
box.pack_start(sink.props.widget,True,True,0)
box.pack_end(bar,False,False,0)
current=0
def start(n):
    global current
    current=n
    player.set_state(Gst.State.NULL)
    player.set_property('uri',files[n].as_uri())
    player.set_state(Gst.State.PLAYING)
    pause.set_label("일시정지")
    print('file',n,files[n].name,flush=True)
def toggle(*_):
    playing=player.get_state(0).state==Gst.State.PLAYING
    player.set_state(Gst.State.PAUSED if playing else Gst.State.PLAYING)
    pause.set_label('재생' if playing else '일시정지')
def button(label,fn):
    btn=Gtk.Button(label=label)
    btn.connect('clicked',fn)
    bar.pack_start(btn,False,False,0)
    return btn
def seek(sec):
    player.seek_simple(Gst.Format.TIME,Gst.SeekFlags.FLUSH|Gst.SeekFlags.ACCURATE,int(Gst.SECOND*sec))
import json
chapters=json.loads((base/'chapters.json').read_bytes())
chapter=[a['time_s'] for a in chapters]
selector=Gtk.ComboBoxText()
for i,mark in enumerate(chapters,1):
    selector.append_text(f"{i:02d}   {mark['title']}")
selector.set_active(0)
def jump(box):
    n=box.get_active()
    if 0<=n<len(chapter):seek(chapter[n])
selection=selector.connect('changed',jump)
bar.pack_start(selector,False,False,0)
def skip(direction):
    sec=player.query_position(Gst.Format.TIME)[1]/Gst.SECOND
    pick=next((s for s in chapter if s>sec+.5),0) if direction>0 else next((s for s in reversed(chapter) if s<sec-1.),0)
    seek(pick)
button('이전 장면',lambda *_:skip(-1))
button('다음 장면',lambda *_:skip(1))
pause=button('일시정지',toggle)
button('처음부터',lambda *_:start(current))
clock=Gtk.Label()
bar.pack_start(clock,True,True,0)
full=False
def switch(*_):
    global full
    full=not full
    if full:
        bar.hide()
        w.fullscreen()
    else:
        w.unfullscreen()
        bar.show_all()
def key(window,event):
    k=Gdk.keyval_name(event.keyval)
    if k=='F11' or (k=='Escape' and full):switch()
    elif k in ['1','2','3','4','5','6','7','8','9']:seek(chapter[int(k)-1])
    elif k in ('Page_Down','Page_Up'):skip(1 if k=='Page_Down' else -1)
    elif k=='space':toggle()
    elif k in ['Left','Right']:
        sec=player.query_position(Gst.Format.TIME)[1]/Gst.SECOND
        player.seek_simple(Gst.Format.TIME,Gst.SeekFlags.FLUSH|Gst.SeekFlags.ACCURATE,int(Gst.SECOND*max(0,sec+(-5 if k=='Left' else 5))))
    else:return False
    return True
w.connect('key-press-event',key)
button('전체 화면  F11',switch)
button('닫기',lambda *_:w.close())
def update():
    t=player.query_position(Gst.Format.TIME)[1]/Gst.SECOND
    d=player.query_duration(Gst.Format.TIME)[1]/Gst.SECOND
    if t>=0 and d>0:
        cue=max((i for i,instant in enumerate(chapter) if instant<=t+.01),default=0)
        if selector.get_active()!=cue:
            selector.handler_block(selection)
            try:
                selector.set_active(cue)
            finally:
                selector.handler_unblock(selection)
        clock.set_text(f'{current+1} / {len(files)}      {t:.1f} s  /  {d:.1f} s       Isaac Sim 녹화 재생')
        if .5<=t<=1.5 or 7<=t<=7.5:print('position',t,d,flush=True)
    return True
def bus_msg(bus,msg):
    if msg.type==Gst.MessageType.ERROR:
        print(msg.parse_error(),flush=True)
        Gtk.main_quit()
    if msg.type==Gst.MessageType.EOS:start(current)
bus=player.get_bus()
bus.add_signal_watch()
bus.connect('message',bus_msg)
GLib.timeout_add(300,update)
w.show_all()
start(0)
if '--fullscreen' in sys.argv:
    def on_mapped():
        switch()
        return False
    GLib.timeout_add(650,on_mapped)
Gtk.main()
player.set_state(Gst.State.NULL)
