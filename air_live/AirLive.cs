using System;
using System.Collections.Generic;
using System.IO;
using System.Drawing;
using System.Windows.Forms;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using System.Diagnostics;

partial class AirLive : GuardedForm {
    [DllImport("user32.dll")] static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll",CharSet=CharSet.Unicode)] static extern int RegisterWindowMessage(string name);
    static readonly int signal=RegisterWindowMessage("AirTouch.AirLive.v1");
    static readonly string pages=Path.Combine(AppDomain.CurrentDomain.BaseDirectory,"Pages");
    readonly List<Uri> rooms=new List<Uri>();
    readonly List<Button> cards=new List<Button>();
    readonly Panel list=new Panel(), player=new Panel();
    readonly Label status=new Label(), heading=new Label();
    readonly Color ink=Color.FromArgb(21,31,51), muted=Color.FromArgb(163,183,209), gold=Color.FromArgb(255,182,68);
    int index=0;
    Panel screen=new Panel{Dock=DockStyle.Fill,BackColor=Color.Black};
    Label notice=new Label{Dock=DockStyle.Fill,TextAlign=ContentAlignment.MiddleCenter,BackColor=Color.Black};
    IntPtr vlc,mediaPlayer;
    int generation;
    bool playing;
    Process resolver;
    Timer monitor=new Timer{Interval=500};
    readonly Stopwatch lifetime=Stopwatch.StartNew();
    readonly Timer retry=new Timer();
    int failures,lastFrames;
    long lastProgress,lastTime,healthySince;
    IntPtr media;
    [StructLayout(LayoutKind.Explicit,Size=60)]
    struct MediaStats {
        [FieldOffset(24)] public int decoded;
        [FieldOffset(32)] public int displayed;
        [FieldOffset(40)] public int playedAudio;
        [FieldOffset(44)] public int lostAudio;
    }
    [DllImport("libvlc",CallingConvention=C)] static extern int libvlc_media_get_stats(IntPtr m,out MediaStats stats);
    void TraceStream(string reason){
        try{
            string file=Path.Combine(AppDomain.CurrentDomain.BaseDirectory,test?"check-stream.log":"stream.log");
            if(File.Exists(file)&&new FileInfo(file).Length>524288)File.WriteAllText(file,"");
            File.AppendAllText(file,DateTime.Now.ToString("s")+" "+rooms[index].Host+rooms[index].AbsolutePath+" "+reason+Environment.NewLine);
        }catch(IOException){}catch(UnauthorizedAccessException){}
    }
    void Retry(string reason){
        if(closing||!playing||retry.Enabled)return;
        StopStream();
        int delay=1<<Math.Min(5,failures);
        delay=Math.Min(30,delay);
        failures=Math.Min(6,failures+1);
        TraceStream(reason+" delay="+delay);
        MessageOnScreen("直播信号中断或暂未开播，"+delay+" 秒后自动重连");
        retry.Interval=delay*1000;
        retry.Start();
    }
    const CallingConvention C=CallingConvention.Cdecl;
    [DllImport("libvlc",CallingConvention=C)] static extern IntPtr libvlc_new(int argc,IntPtr argv);
    [DllImport("libvlc",CallingConvention=C)] static extern void libvlc_release(IntPtr v);
    [DllImport("libvlc",CallingConvention=C)] static extern IntPtr libvlc_media_new_location(IntPtr v,string url);
    [DllImport("libvlc",CallingConvention=C)] static extern void libvlc_media_add_option(IntPtr m,string option);
    [DllImport("libvlc",CallingConvention=C)] static extern void libvlc_media_release(IntPtr m);
    [DllImport("libvlc",CallingConvention=C)] static extern IntPtr libvlc_media_player_new_from_media(IntPtr m);
    [DllImport("libvlc",CallingConvention=C)] static extern void libvlc_media_player_set_hwnd(IntPtr p,IntPtr h);
    [DllImport("libvlc",CallingConvention=C)] static extern int libvlc_media_player_play(IntPtr p);
    [DllImport("libvlc",CallingConvention=C)] static extern void libvlc_media_player_stop(IntPtr p);
    [DllImport("libvlc",CallingConvention=C)] static extern void libvlc_media_player_release(IntPtr p);
    [DllImport("libvlc",CallingConvention=C)] static extern int libvlc_media_player_get_state(IntPtr p);
    [DllImport("libvlc",CallingConvention=C)] static extern long libvlc_media_player_get_time(IntPtr p);
    [DllImport("libvlc",CallingConvention=C)] static extern int libvlc_video_get_size(IntPtr p,uint n,out uint w,out uint h);
    [DllImport("libvlc",CallingConvention=C)] static extern IntPtr libvlc_audio_equalizer_new();
    [DllImport("libvlc",CallingConvention=C)] static extern void libvlc_audio_equalizer_release(IntPtr eq);
    [DllImport("libvlc",CallingConvention=C)] static extern int libvlc_audio_equalizer_set_preamp(IntPtr eq,float db);
    [DllImport("libvlc",CallingConvention=C)] static extern int libvlc_audio_equalizer_set_amp_at_index(IntPtr eq,float db,uint band);
    [DllImport("libvlc",CallingConvention=C)] static extern int libvlc_media_player_set_equalizer(IntPtr player,IntPtr eq);
    [DllImport("libvlc",CallingConvention=C)] static extern float libvlc_media_player_get_fps(IntPtr p);
    Button tone;
    [DllImport("libvlc",CallingConvention=C)] static extern void libvlc_audio_toggle_mute(IntPtr player);
    bool clearVoice;
    long audioCheck;
    [DllImport("libvlc",CallingConvention=C)] static extern int libvlc_audio_output_set(IntPtr player,string module);
    static IntPtr CreateVlc(){
        // Keep video hardware acceleration automatic and bypass time stretching at 1x.
        string[] args={"--ignore-config","--avcodec-hw=any","--no-audio-time-stretch","--audio-resampler=speex_resampler"};
        IntPtr argv=Marshal.AllocHGlobal(IntPtr.Size*args.Length);
        var values=new IntPtr[args.Length];
        try{
            for(int i=0;i<args.Length;i++){
                values[i]=Marshal.StringToHGlobalAnsi(args[i]);
                Marshal.WriteIntPtr(argv,i*IntPtr.Size,values[i]);
            }
            IntPtr p=libvlc_new(args.Length,argv);
            return p!=IntPtr.Zero?p:libvlc_new(0,IntPtr.Zero);
        }finally{
            foreach(var value in values)Marshal.FreeHGlobal(value);
            Marshal.FreeHGlobal(argv);
        }
    }
    void ApplyTone(){
        if(mediaPlayer==IntPtr.Zero)return;
        IntPtr eq=clearVoice?libvlc_audio_equalizer_new():IntPtr.Zero;
        try{
            if(eq!=IntPtr.Zero){
                libvlc_audio_equalizer_set_preamp(eq,-2f);
                float[] gains={-9,-4,-1.5f,0,1,2,1,0,0,0};
                for(uint i=0;i<gains.Length;i++)libvlc_audio_equalizer_set_amp_at_index(eq,gains[i],i);
            }
            clearVoice=libvlc_media_player_set_equalizer(mediaPlayer,eq)==0&&eq!=IntPtr.Zero;
            tone.Text=clearVoice?"降鸣":"原声";
        }finally{if(eq!=IntPtr.Zero)libvlc_audio_equalizer_release(eq);}
    }
    bool test;
    static readonly string log=Path.Combine(AppDomain.CurrentDomain.BaseDirectory,"check.txt");
    static Font Face(float size){return new Font("Microsoft YaHei UI",size,FontStyle.Regular,GraphicsUnit.Pixel);}
    Button Btn(string text,int width){
        var b=new Button{Text=text,Width=width,Height=44,FlatStyle=FlatStyle.Flat,ForeColor=Color.White,BackColor=Color.FromArgb(37,53,79),Cursor=Cursors.Hand,Font=Face(16)};
        b.FlatAppearance.BorderSize=0;
        return b;
    }
    AirLive(bool check){
        test=check;
        Text="AirLive | AirTouch Lab";
        BackColor=ink; ForeColor=Color.White; Font=Face(16);
        ClientSize=new Size(1120,700);MinimumSize=new Size(780,530);
        StartPosition=FormStartPosition.CenterScreen;
        KeyPreview=true; DoubleBuffered=true;
        list.Size=new Size(680,440);
        var title=new Label{Text="AirLive",Font=Face(38),Bounds=new Rectangle(0,0,240,63)};
        list.Controls.Add(title);
        var refresh=Btn("刷新列表",112);refresh.Location=new Point(568,10);
        refresh.Click+=(s,e)=>{LoadRooms();};list.Controls.Add(refresh);
        status.Bounds=new Rectangle(4,388,674,50);status.ForeColor=muted;list.Controls.Add(status);
        Controls.Add(list); Resize+=(s,e)=>Place();
        player.Dock=DockStyle.Fill;player.Visible=false;Controls.Add(player);
        Move+=(s,e)=>AlignChat();screen.Resize+=(s,e)=>AlignChat();
        chatButton=Btn("弹幕 · 开",112);chatButton.Dock=DockStyle.Right;
        chatButton.Click+=(s,e)=>{chatEnabled=!chatEnabled;if(chatEnabled)StartChat();else{EndChat();chatButton.Text="弹幕 · 关";}};
        var expand=Btn("全屏",72);expand.Dock=DockStyle.Right;expand.Click+=(s,e)=>Full(true);
        var back=Btn("‹  返回列表",130);back.Location=new Point(5,5);back.Click+=(s,e)=>Back();
        var reload=Btn("重新加载",106); reload.Dock=DockStyle.Right;
        reload.Click+=(s,e)=>{Open();};
        heading.Bounds=new Rectangle(140,14,190,32);
        tone=Btn("原声",72);tone.Dock=DockStyle.Right;
        tone.Click+=(s,e)=>{clearVoice=!clearVoice;ApplyTone();};
        bar.Resize+=(s,e)=>heading.Width=Math.Min(190,Math.Max(40,bar.Width-636));
        var browser=Btn("浏览器打开",126); browser.Dock=DockStyle.Right;
        browser.Click+=(s,e)=>{var url=rooms[index].AbsoluteUri;try{System.Diagnostics.Process.Start(url);Back();}catch(Exception ex){heading.Text=ex.Message;}};
        sound=Btn("声音 · 开",112);sound.Dock=DockStyle.Right;sound.Visible=false;
        sound.Click+=async(s,e)=>{
            var view=site;if(view==null||test)return;
            try{
                bool enable=sound.Text!="声音 · 开";
                view.CoreWebView2.IsMuted=!enable;
                await view.ExecuteScriptAsync(enable?
                    "window.airSilent=false;document.querySelectorAll('.air-player video').forEach(v=>{v.muted=false;if(!v.volume)v.volume=.5;v.play().catch(()=>{});})":
                    "window.airSilent=true");
                if(site==view)sound.Text=enable?"声音 · 开":"点击开声";
            }catch{if(site==view)sound.Text="点击开声";}
        };
        bar.Controls.AddRange(new Control[]{back,heading,expand,chatButton,sound,tone,browser,reload});player.Controls.Add(bar);
        screen.Controls.Add(notice);player.Controls.Add(screen);screen.BringToFront();
        monitor.Tick+=(s,e)=>Watch();
        retry.Tick+=(s,e)=>{retry.Stop();if(playing&&!closing)Open(true);};
        FormClosing+=Shutdown;
        Place();LoadRooms();SetupDouyu();
        if(test)Shown+=async(s,e)=>{if(checkOfficial)await CheckOfficial();else if(reconnectTest)await CheckReconnect();else await Check();};
    }
    void Place(){list.Location=new Point((ClientSize.Width-list.Width)/2,(ClientSize.Height-list.Height)/2);}
    void LoadRooms(){
        foreach(var b in cards)b.Dispose();
        cards.Clear();rooms.Clear();index=0;
        try{
            var files=Directory.GetFiles(Directory.CreateDirectory(pages).FullName,"*.url");Array.Sort(files);
            foreach(var path in files){
                foreach(var line in File.ReadLines(path)){
                    if(!line.StartsWith("URL=",StringComparison.OrdinalIgnoreCase))continue;
                    Uri url;
                    if(!Uri.TryCreate(line.Substring(4).Trim(),UriKind.Absolute,out url)||url.Scheme!="https")break;
                    bool dy=url.Host=="www.douyu.com"||url.Host=="douyu.com";
                    if(!dy && url.Host!="live.bilibili.com")break;
                    int n=rooms.Count;
                    rooms.Add(url);
                    var name=Path.GetFileNameWithoutExtension(path);
                    int cut=name.LastIndexOf(" - ");if(cut>0)name=name.Substring(0,cut);
                    var card=Btn((n+1).ToString("00")+"    "+name+"      /      "+(dy?"斗鱼":"哔哩哔哩"),332);
                    card.TextAlign=ContentAlignment.MiddleLeft;card.Padding=new Padding(14,0,0,0);
                    card.Click+=(s,e)=>{index=n;PaintCards();Open();};
                    list.Controls.Add(card);cards.Add(card);break;
                }
            }
        }catch(Exception ex){status.Text=ex.Message;return;}
        PaintCards();
    }
    void PaintCards(){
        for(int i=0;i<cards.Count;i++){
            var b=cards[i]; b.Visible=i/4==index/4;
            b.Bounds=new Rectangle(0,80+(i%4)*75,680,65);
            b.BackColor=i==index?gold:Color.FromArgb(37,53,79);
            b.ForeColor=i==index?ink:Color.White;
        }
        status.Text=rooms.Count==0?"未找到直播间，请检查 Pages":String.Format("{0} / {1}      下挥换台     捏合进入     左拨退出",index+1,rooms.Count);
    }
    Task cleanup=Task.FromResult(0);
    bool closing;
    async void Shutdown(object sender,FormClosingEventArgs e){
        if(closing)return;
        closing=true;e.Cancel=true;
        Hide();StopStream();
        await Task.Yield();
        if(await Task.WhenAny(cleanup,Task.Delay(3500))==cleanup && vlc!=IntPtr.Zero)
            await Task.WhenAny(Task.Run(()=>libvlc_release(vlc)),Task.Delay(1200));
        Close();
    }
    void StopStream(){
        generation++;retry.Stop();monitor.Stop();EndChat();CloseSite();
        if(resolver!=null){try{if(!resolver.HasExited)resolver.Kill();}catch(InvalidOperationException){}resolver=null;}
        if(mediaPlayer!=IntPtr.Zero){
            var old=mediaPlayer;var source=media;media=IntPtr.Zero;
            mediaPlayer=IntPtr.Zero;
            cleanup=Task.Run(()=>{
                libvlc_media_player_stop(old);
                libvlc_media_player_release(old);
                libvlc_media_release(source);
            });
        }
    }
    void MessageOnScreen(string text){notice.Text=text;notice.Visible=true;}
    void Watch(){
        if(closing||mediaPlayer==IntPtr.Zero)return;
        int state=libvlc_media_player_get_state(mediaPlayer);
        if(state>=5){Retry("vlc-state="+state);return;}
        long now=lifetime.ElapsedMilliseconds;
        uint w,h;
        if(libvlc_video_get_size(mediaPlayer,0,out w,out h)==0 && w>0){
            AlignChat();notice.Visible=false;heading.Text=cards[index].Text+"   ·   "+h+"p";
            MediaStats stats;
            long position=libvlc_media_player_get_time(mediaPlayer);
            bool measured=libvlc_media_get_stats(media,out stats)!=0 && stats.decoded>0;
            if(measured && position>=3000 && now>=audioCheck){
                TraceStream("audio played="+stats.playedAudio+" lost="+stats.lostAudio);
                audioCheck=now+30000;
            }
            bool changed=measured?stats.decoded!=lastFrames:position>0&&position!=lastTime;
            if(changed){
                if(healthySince<0){
                    healthySince=now;
                    TraceStream("playing "+w+"x"+h+" fps="+libvlc_media_player_get_fps(mediaPlayer));
                }
                lastProgress=now;
                if(now-healthySince>=15000)failures=0;
            }else healthySince=-1;
            lastFrames=stats.decoded;lastTime=position;
        }
        if(now-lastProgress>(lastFrames>0?12000:18000))
            Retry("no-progress state="+state+" decoded="+lastFrames+" position="+lastTime);
    }
    async void Open(bool automatic=false){
        if(rooms.Count==0||closing)return;
        if(!automatic)failures=0;
        StopStream();int ticket=generation;
        playing=true;list.Hide();player.Show();
        heading.Text=cards[index].Text;
        MessageOnScreen(automatic?"正在自动重连…":"正在连接直播间…");
        try{
            var previous=cleanup;
            await Task.WhenAny(previous,Task.Delay(4000));
            if(ticket!=generation)return;
            if(!previous.IsCompleted){Retry("cleanup-timeout");return;}
            if(official&&Douyu(rooms[index])){await PlaySite(ticket);return;}
            bool original=Douyu(rooms[index]);
            bool bili=rooms[index].Host=="live.bilibili.com"&&failures%2==0;
            if(bili)MessageOnScreen("正在获取 B 站直播画质…");
            if(original)MessageOnScreen("正在获取斗鱼原画…");
            string result=original?await OriginalStream(ticket,failures%2==1):bili?await BiliStream(ticket):null;
            if(ticket!=generation)return;
            if(result==null){
                string exe=Path.Combine(AppDomain.CurrentDomain.BaseDirectory,@"env\Scripts\streamlink.exe");
                var info=new ProcessStartInfo(exe,"--stream-url --http-timeout 7 "+rooms[index].GetLeftPart(UriPartial.Path)+" best"){
                    UseShellExecute=false,CreateNoWindow=true,RedirectStandardOutput=true,RedirectStandardError=true};
                using(var proc=Process.Start(info)){
                    resolver=proc;
                    var output=proc.StandardOutput.ReadToEndAsync();
                    var error=proc.StandardError.ReadToEndAsync();
                    if(!await Task.Run(()=>proc.WaitForExit(23000))){
                        if(ticket!=generation)return;
                        Retry("resolver-timeout");return;
                    }
                    result=(await output).Trim();string detail=await error;
                    if(ticket!=generation)return;
                    resolver=null;
                    if(proc.ExitCode!=0){
                        Retry((detail+" "+result).Contains("No playable streams")?"no-stream":"resolver-error="+proc.ExitCode);
                        return;
                    }
                }
            }
            Uri url;
            if(!Uri.TryCreate(result,UriKind.Absolute,out url)||(url.Scheme!="https"&&url.Scheme!="http")){
                Retry("no-stream");return;
            }
            if(vlc==IntPtr.Zero)vlc=CreateVlc();
            if(vlc==IntPtr.Zero)throw new Exception("播放器初始化失败");
            IntPtr m=libvlc_media_new_location(vlc,url.AbsoluteUri);
            if(m==IntPtr.Zero)throw new Exception("无法读取直播地址");
            if(bili)libvlc_media_add_option(m,":http-user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36");
            libvlc_media_add_option(m,":http-referrer="+rooms[index].AbsoluteUri);
            libvlc_media_add_option(m,":network-caching=1200");
            libvlc_media_add_option(m,":avcodec-hw=any");
            if(test)libvlc_media_add_option(m,":no-audio");
            mediaPlayer=libvlc_media_player_new_from_media(m);
            if(mediaPlayer==IntPtr.Zero)libvlc_media_release(m);else media=m;
            if(mediaPlayer==IntPtr.Zero)throw new Exception("无法创建播放器");
            libvlc_media_player_set_hwnd(mediaPlayer,screen.Handle);
            MessageOnScreen("正在缓冲…");
            int audioOutput=libvlc_audio_output_set(mediaPlayer,"directsound");
            TraceStream("audio output="+(audioOutput==0?"directsound":"default")+" eq="+clearVoice);
            audioCheck=0;
            if(clearVoice)ApplyTone();
            if(libvlc_media_player_play(mediaPlayer)!=0)throw new Exception("播放失败");
            lastProgress=lifetime.ElapsedMilliseconds;healthySince=-1;lastFrames=0;lastTime=-1;monitor.Start();StartChat();
        }catch(Exception ex){if(ticket==generation){Retry("exception="+ex.GetType().Name);}}
    }
    void Back(){
        if(!playing){Close();return;}
        Full(false);StopStream();playing=false;player.Hide();list.Show();PaintCards();
    }
    void Act(int code){
        if(code==4){if(!full)Back();return;}
        if(playing){if(code==3)Full(!full);return;}
        if(rooms.Count==0)return;
        if(code==2){index=(index+1)%rooms.Count;PaintCards();}
        if(code==3)Open();
    }
    protected override void WndProc(ref Message m){
        if(signal!=0&&m.Msg==signal){
            if(GetForegroundWindow()==Handle&&!test)Gesture((int)m.WParam,!playing&&!full,Act);
            return;
        }
        base.WndProc(ref m);
    }
    protected override bool ProcessCmdKey(ref Message m,Keys k){
        if(playing&&k==Keys.M&&mediaPlayer!=IntPtr.Zero){
            libvlc_audio_toggle_mute(mediaPlayer);return true;
        }
        if(playing&&k==Keys.F11){Full(!full);return true;}
        if(k==Keys.Escape){if(full)Full(false);else Back();return true;}
        if(!playing&&(k==Keys.Down||k==Keys.Enter)){Act(k==Keys.Down?2:3);return true;}
        return base.ProcessCmdKey(ref m,k);
    }
    async Task CheckOfficial(){
        index=rooms.FindIndex(r=>Douyu(r));
        if(index<0){Close();return;}
        Open();
        await Task.Delay(21000);
        if(site!=null && site.CoreWebView2!=null){
            TraceStream("geometry "+await site.ExecuteScriptAsync("[innerWidth,innerHeight,...Array.from(document.querySelectorAll('.air-player,video'),el=>[el.tagName,el.clientWidth,el.clientHeight,el.videoWidth,el.videoHeight,el.paused,el.currentTime,el.classList.contains('air-player')])]"));
            Act(3);Act(4);TraceStream("full="+full);
            Act(3);Back();
        }
        Close();
    }
    static bool reconnectTest;
    async Task CheckReconnect(){
        index=rooms.FindIndex(r=>Douyu(r));
        if(index<0){Close();return;}
        chatEnabled=false;
        Open();
        for(int pass=0;pass<3;pass++){
            int count=0;
            while(!closing && (mediaPlayer==IntPtr.Zero||lastFrames<15) && count++<100)await Task.Delay(250);
            if(closing)return;
            if(lastFrames<15||mediaPlayer==IntPtr.Zero){TraceStream("check failed");Close();return;}
            TraceStream("check pass="+pass+" decoded="+lastFrames);
            if(pass==2)break;
            monitor.Stop();
            var current=mediaPlayer;
            await Task.Run(()=>libvlc_media_player_stop(current));
            if(closing)return;
            Watch();
            if(!retry.Enabled){TraceStream("check retry missing");Close();return;}
        }
        Retry("check cancel");
        Back();
        int token=generation;
        await Task.Delay(4500);
        TraceStream("cancelled="+(!retry.Enabled&&!playing&&mediaPlayer==IntPtr.Zero&&token==generation));
        Close();
    }
    async Task Check(){
        File.WriteAllText(log,"rooms="+rooms.Count+Environment.NewLine);
        index=rooms.FindIndex(r=>(Array.IndexOf(Environment.GetCommandLineArgs(),"--bili")>=0 ? r.Host=="live.bilibili.com" : Douyu(r)));
        if(index<0){Close();return;}
        Act(3);
        for(int i=0;i<36;i++){
            await Task.Delay(1000);
            if(IsDisposed)return;
            if(mediaPlayer==IntPtr.Zero){File.AppendAllText(log,notice.Text+Environment.NewLine);continue;}
            uint w,h;libvlc_video_get_size(mediaPlayer,0,out w,out h);
            long t=libvlc_media_player_get_time(mediaPlayer);
            File.AppendAllText(log,w+"x"+h+" "+t+Environment.NewLine);
            if(i==6||i==10){Act(3);File.AppendAllText(log,"full="+full+" bounds="+Bounds+Environment.NewLine);}
            if(i==9 && chat!=null && chat.CoreWebView2!=null){
                var info=await chat.ExecuteScriptAsync("[document.title,document.querySelectorAll('.Barrage-content').length,document.querySelectorAll('.ChatItem').length,document.querySelectorAll('video').length]");
                File.AppendAllText(log,info+Environment.NewLine);
            }
            if(comments!=null)File.AppendAllText(log,"overlay="+comments.Bounds+" visible="+comments.Visible+" received="+received+Environment.NewLine);
            if(i>12&&w>0&&received>0)break;
        }
        File.AppendAllText(log,"comments="+received+" ");Act(4);Act(2);await Task.WhenAny(cleanup,Task.Delay(4000));File.AppendAllText(log,"released="+(mediaPlayer==IntPtr.Zero && cleanup.IsCompleted)+" index="+index);
        Close();
    }
    [STAThread] static void Main(string[] args){
        Application.EnableVisualStyles();
        loginAtStart=args.Length>0&&args[0]=="--login";
        checkOfficial=args.Length>0&&args[0]=="--check-official";
        reconnectTest=args.Length>0&&args[0]=="--check-retry";
        Application.Run(new AirLive(checkOfficial||reconnectTest||(args.Length>0&&args[0]=="--check")));
    }
}



