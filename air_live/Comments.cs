using System;
using System.Drawing;
using System.Windows.Forms;
using System.Collections.Generic;
using System.IO;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.WinForms;

class Comments : Form {
    protected override bool ShowWithoutActivation {get{return true;}}
    protected override CreateParams CreateParams {get{var cp=base.CreateParams;cp.ExStyle|=0x080800A0;return cp;}}
    [System.Runtime.InteropServices.DllImport("winmm.dll")] static extern uint timeBeginPeriod(uint ms);
    [System.Runtime.InteropServices.DllImport("winmm.dll")] static extern uint timeEndPeriod(uint ms);
    readonly Timer tick=new Timer{Interval=15};
    readonly System.Diagnostics.Stopwatch clock=System.Diagnostics.Stopwatch.StartNew();
    readonly Queue<string> queue=new Queue<string>();
    class Line { public Bitmap image; public int x,y; public long start; }
    readonly List<Line> lines=new List<Line>();
    long[] available=new long[1];
    int lane;
    long next;
    bool precise;
    const int Speed=125;
    public Comments(){
        StartPosition=FormStartPosition.Manual;AutoScaleMode=AutoScaleMode.None;FormBorderStyle=FormBorderStyle.None;ShowInTaskbar=false;
        BackColor=TransparencyKey=Color.FromArgb(2,2,3);Opacity=0.90;DoubleBuffered=true;
        Font=new Font("Microsoft YaHei UI",30,FontStyle.Bold,GraphicsUnit.Pixel);
        tick.Tick+=(s,e)=>Advance();
        Resize+=(s,e)=>{
            long now=clock.ElapsedMilliseconds;
            Array.Clear(available,0,available.Length);
            foreach(var l in lines){
                l.x=Math.Min(l.x,Width-1);
                l.start=now-(Width-l.x)*1000L/Speed;
                int r=(l.y-8)/46;
                available[r]=Math.Max(available[r],now+(l.x+l.image.Width+56-Width)*1000L/Speed);
            }
            Invalidate();
        };
    }
    void ClearLines(){
        foreach(var l in lines)l.image.Dispose();
        lines.Clear();Array.Clear(available,0,available.Length);
    }
    void StopClock(){
        tick.Stop();
        if(precise){timeEndPeriod(1);precise=false;}
    }
    public void Push(string s){
        if(queue.Count>=10)queue.Dequeue();
        queue.Enqueue(s);
        if(!tick.Enabled){precise=timeBeginPeriod(1)==0;tick.Start();}
    }
    void Advance(){
        long now=clock.ElapsedMilliseconds;
        if(now>=next && queue.Count>0){
            int count=Math.Max(1,(Height-8)/46);
            if(count>available.Length)Array.Resize(ref available,count);
            for(int k=0;k<count;k++){
                int row=(lane+k)%count;
                if(available[row]>now)continue;
                string msg=queue.Dequeue();
                Bitmap bmp;
                int width;
                if(msg.StartsWith("png:")){
                    try{
                        using(var stream=new MemoryStream(Convert.FromBase64String(msg.Substring(4))))
                        using(var image=new Bitmap(stream)){
                            if(image.Height!=46||image.Width>1800)continue;
                            bmp=new Bitmap(image);
                            width=bmp.Width;
                        }
                    }catch(ArgumentException){continue;}catch(FormatException){continue;}
                }else{
                msg=msg.Substring(4);
                width=TextRenderer.MeasureText(msg,Font).Width+12;
                bmp=new Bitmap(width,46);
                using(var g=Graphics.FromImage(bmp)){
                    g.Clear(BackColor);
                    g.SmoothingMode=System.Drawing.Drawing2D.SmoothingMode.AntiAlias;
                    using(var path=new System.Drawing.Drawing2D.GraphicsPath())
                    using(var pen=new Pen(Color.FromArgb(54,54,60),2.6f)){
                        pen.LineJoin=System.Drawing.Drawing2D.LineJoin.Round;
                        path.AddString(msg,Font.FontFamily,(int)Font.Style,Font.Size,new PointF(4,2),StringFormat.GenericTypographic);
                        g.DrawPath(pen,path);
                        g.FillPath(Brushes.White,path);
                    }
                }
                }
                lines.Add(new Line{image=bmp,x=Width,y=8+row*46,start=now});
                available[row]=now+(width+56)*1000L/Speed;
                next=now+85;lane=(row+1)%count;break;
            }
        }
        for(int i=lines.Count-1;i>=0;i--){
            var l=lines[i];
            int x=Width-(int)((now-l.start)*Speed/1000);
            if(x==l.x)continue;
            Invalidate(new Rectangle(x,l.y,l.image.Width+l.x-x,46));
            l.x=x;
            if(x+l.image.Width<=0){l.image.Dispose();lines.RemoveAt(i);}
        }
        if(queue.Count==0&&lines.Count==0)StopClock();
    }
    protected override void OnPaint(PaintEventArgs e){
        foreach(var l in lines)e.Graphics.DrawImageUnscaled(l.image,l.x,l.y);
    }
    protected override void Dispose(bool d){
        if(d && !IsDisposed){StopClock();tick.Dispose();ClearLines();}
        base.Dispose(d);
    }
}

partial class AirLive {
    readonly Panel bar=new Panel{Dock=DockStyle.Top,Height=54};
    Button chatButton;
    bool full,chatEnabled=true;
    Rectangle normal;
    FormWindowState oldState;
    Comments comments;
    WebView2 chat;
    int received;
    void Full(bool enter){
        if(full==enter)return;
        full=enter;
        if(enter){
            oldState=WindowState;var bounds=Screen.FromControl(this).Bounds;
            normal=WindowState==FormWindowState.Normal?Bounds:RestoreBounds;
            WindowState=FormWindowState.Normal;FormBorderStyle=FormBorderStyle.None;
            bar.Hide();Bounds=bounds;
        }else{
            FormBorderStyle=FormBorderStyle.Sizable;Bounds=normal;WindowState=oldState;bar.Show();
        }
        AlignChat();
    }
    void AlignChat(){
        if(comments==null||comments.IsDisposed||WindowState==FormWindowState.Minimized)return;
        var rect=screen.RectangleToScreen(screen.ClientRectangle);
        if(rect.Width<1||rect.Height<1)return;
        uint w,h;
        if(mediaPlayer!=IntPtr.Zero&&libvlc_video_get_size(mediaPlayer,0,out w,out h)==0&&w>0&&h>0){
            double scale=Math.Min((double)rect.Width/w,(double)rect.Height/h);
            int cw=(int)Math.Round(w*scale),ch=(int)Math.Round(h*scale);
            rect=new Rectangle(rect.X+(rect.Width-cw)/2,rect.Y+(rect.Height-ch)/2,cw,ch);
        }
        rect.Height=Math.Max(1,rect.Height*3/4);
        if(comments.Bounds!=rect)comments.Bounds=rect;
        if(!comments.Visible&&Visible)comments.Show(this);
    }
    void EndChat(){
        var old=chat;chat=null;
        if(old!=null)old.Dispose();
        if(comments!=null){comments.Dispose();comments=null;}
    }
    async void StartChat(){
        if(!chatEnabled||!playing)return;
        EndChat();received=0;chatButton.Text="弹幕 · 等待";
        var view=new WebView2{Width=960,Height=540,Left=-2000,Top=0,TabStop=false};
        chat=view;Controls.Add(view);
        try{
            var env=await CoreWebView2Environment.CreateAsync(null,Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"AirLiveChat"));
            if(chat!=view)return;
            await view.EnsureCoreWebView2Async(env);
            if(chat!=view)return;
            var core=view.CoreWebView2;
            core.IsMuted=true;
            core.NewWindowRequested+=(s,e)=>e.Handled=true;
            core.AddWebResourceRequestedFilter("*",CoreWebView2WebResourceContext.All);
            core.WebResourceRequested+=(s,e)=>{
                string u=e.Request.Uri.ToLowerInvariant();
                if(e.ResourceContext==CoreWebView2WebResourceContext.Media||u.Contains(".flv")||u.Contains(".m3u8")||u.Contains(".m4s")||u.Contains(".mp4")||u.Contains(".ts?"))
                    e.Response=env.CreateWebResourceResponse(null,403,"Blocked","");
            };
            core.WebMessageReceived+=(s,e)=>{
                Uri origin;
                if(chat!=view||!Uri.TryCreate(e.Source,UriKind.Absolute,out origin)||origin.Host!=rooms[index].Host)return;
                string msg;try{msg=e.TryGetWebMessageAsString();}catch{return;}
                if(String.IsNullOrWhiteSpace(msg)||msg.Length>240000||(!msg.StartsWith("air:")&&!msg.StartsWith("img:")))return;
                if(comments==null||comments.IsDisposed){comments=new Comments();AlignChat();}
                received++;chatButton.Text="弹幕 · 开";comments.Push(msg.StartsWith("img:")?"png:"+msg.Substring(4):"txt:"+msg.Substring(4));
            };
            await core.AddScriptToExecuteOnDocumentCreatedAsync(@"
if(window===top){
 const sel=location.hostname.includes('douyu')?'.ChatItem .Barrage-content,.Barrage-listItem .Barrage-content':'.chat-item.danmaku-item .danmaku-item-right,.danmaku-item .danmaku-content';
 const seen=new WeakMap();
 function emit(el){
   let node=el;
   if(el.querySelector('img')){
     node=el.cloneNode(true);
     node.querySelectorAll('img').forEach(i=>i.replaceWith(i.alt||i.title||i.getAttribute('data-emoji')||'[表情]'));
   }
   const text=node.textContent.trim();
   if(!text||seen.get(el)===text)return;
   seen.set(el,text);
   const clipped=Array.from(new Intl.Segmenter(undefined,{granularity:'grapheme'}).segment(text.slice(0,256)),s=>s.segment).slice(0,42).join('');
   if(/[\p{Extended_Pictographic}\p{Regional_Indicator}\u20e3\ufe0f]/u.test(clipped)){
     const c=document.createElement('canvas'), g=c.getContext('2d');
     const font='bold 30px Segoe UI Emoji, Microsoft YaHei UI, sans-serif';
     g.font=font;c.width=Math.min(1800,Math.ceil(g.measureText(clipped).width)+14);c.height=46;
     g.font=font;g.fillStyle='#020203';g.fillRect(0,0,c.width,46);
     g.lineJoin='round';g.lineWidth=2.6;g.strokeStyle='#36363c';g.fillStyle='white';
     g.strokeText(clipped,5,35);g.fillText(clipped,5,35);
     window.chrome.webview.postMessage('img:'+c.toDataURL().split(',')[1]);
   }else window.chrome.webview.postMessage('air:'+clipped);
 }
 function scan(n){
   if(n.nodeType!==1)return;
   if(n.matches(sel))emit(n);
   n.querySelectorAll(sel).forEach(emit);
 }
 document.addEventListener('play',e=>{if(e.target.pause)e.target.pause()},true);
 new MutationObserver(records=>{
   for(const r of records){
     const target=r.target.nodeType===1?r.target:r.target.parentElement;
     const el=target&&target.closest(sel);
     if(el)emit(el);
     r.addedNodes.forEach(scan);
   }
 }).observe(document,{childList:true,subtree:true,characterData:true});
 setInterval(()=>Array.from(document.querySelectorAll(sel)).slice(-10).forEach(emit),2000);
}");
            if(chat==view)core.Navigate(rooms[index].AbsoluteUri);
        }catch{if(chat==view){EndChat();chatButton.Text="弹幕 · 失败";}}
    }
}


