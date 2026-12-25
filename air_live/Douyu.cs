using System;
using System.Drawing;
using System.IO;
using System.Windows.Forms;
using System.Threading.Tasks;
using Microsoft.Web.WebView2.WinForms;
using Microsoft.Web.WebView2.Core;

partial class AirLive {
    Button sound;
    static readonly string profile=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"AirLive","Douyu");
    static readonly string pref=Path.Combine(profile,"official.enabled");
    static bool checkOfficial,loginAtStart;
    bool official,checking,accountOpen;
    Button mode;
    WebView2 site;
    readonly Timer statsTimer=new Timer{Interval=2000};
    long previousFrames=-1,previousAt;
    bool Douyu(Uri uri){return uri.Scheme=="https"&&(uri.Host=="douyu.com"||uri.Host.EndsWith(".douyu.com",StringComparison.OrdinalIgnoreCase));}
    void SetMode(bool value){
        official=value;mode.Text=value?"斗鱼 · 官方播放器":"斗鱼 · 直连 VLC";
        if(test)return;
        try{
            Directory.CreateDirectory(profile);
            File.WriteAllText(pref,value?"1":"0");
        }catch(Exception){status.Text="本次已切换，无法保存播放偏好";}
    }
    void SetupDouyu(){
        var biliLogin=Btn("B站登录",98);biliLogin.Location=new Point(137,10);
        biliLogin.Click+=(s,e)=>Account(true);list.Controls.Add(biliLogin);
        if(Array.IndexOf(Environment.GetCommandLineArgs(),"--bili-login")>=0)Shown+=(s,e)=>Account(true);
        var login=Btn("斗鱼登录",114);login.Location=new Point(438,10);
        mode=Btn("",180);mode.Location=new Point(244,10);
        list.Controls.AddRange(new Control[]{login,mode});
        official=checkOfficial;
        if(!test)try{official=File.Exists(pref)&&File.ReadAllText(pref)=="1";}catch(IOException){}
        mode.Text=official?"斗鱼 · 官方播放器":"斗鱼 · 直连 VLC";
        mode.Click+=(s,e)=>SetMode(!official);
        login.Click+=(s,e)=>Account();
        statsTimer.Tick+=async(s,e)=>await SampleSite();
        if(loginAtStart)Shown+=(s,e)=>Account();
    }
    async Task InitSite(WebView2 v,bool account,bool bili=false){
        string folder=bili?Path.Combine(Path.GetDirectoryName(profile),"Bilibili"):profile;
        var options=new CoreWebView2EnvironmentOptions("--autoplay-policy=no-user-gesture-required");
        var env=await CoreWebView2Environment.CreateAsync(null,test?folder+"-check":folder,options);
        if(v.IsDisposed)return;
        await v.EnsureCoreWebView2Async(env);
        if(v.IsDisposed)return;
        var core=v.CoreWebView2;
        core.Settings.AreHostObjectsAllowed=false;
        core.Settings.IsWebMessageEnabled=false;
        core.IsMuted=test||account;
        core.NewWindowRequested+=(s,e)=>{e.Handled=true;};
        core.NavigationStarting+=(s,e)=>{
            Uri u;
            if(!Uri.TryCreate(e.Uri,UriKind.Absolute,out u)||(bili?!(u.Scheme=="https"&&(u.Host=="bilibili.com"||u.Host.EndsWith(".bilibili.com",StringComparison.OrdinalIgnoreCase))):!Douyu(u)))e.Cancel=true;
        };
        core.PermissionRequested+=(s,e)=>{e.State=CoreWebView2PermissionState.Deny;};
        v.ZoomFactor=.85;
    }
    void Account(bool bili=false){
        if(accountOpen||playing)return;
        accountOpen=true;
        using(var f=new Form{Text=bili?"AirLive  /  B站官方登录    passport.bilibili.com":"AirLive  /  斗鱼官方登录    www.douyu.com",ClientSize=new Size(1100,720),
            StartPosition=FormStartPosition.CenterParent,BackColor=ink,ForeColor=Color.White}){
            var v=new WebView2{Dock=DockStyle.Fill};
            var strip=new Panel{Dock=DockStyle.Top,Height=54};
            var label=new Label{Text=bili?"请用哔哩哔哩客户端扫码，登录成功后点击右侧按钮。":"请在斗鱼官网点击登录并扫码。确认头像出现后，点击右侧按钮。",AutoSize=true,Location=new Point(12,17),Font=Face(15)};
            var done=Btn(bili?"完成，返回 VLC":"完成并使用官方播放器",215);done.Dock=DockStyle.Right;
            done.Click+=(s,e)=>{if(!bili)SetMode(true);f.Close();};
            strip.Controls.AddRange(new Control[]{label,done});
            f.Controls.Add(v);f.Controls.Add(strip);
            f.Shown+=async(s,e)=>{
                try{await InitSite(v,true,bili);if(!v.IsDisposed)v.Source=new Uri(bili?"https://passport.bilibili.com/login":"https://www.douyu.com/");}
                catch{if(!label.IsDisposed)label.Text="登录页加载失败，请关闭后重试";}
            };
            try{f.ShowDialog(this);}finally{accountOpen=false;}
        }
    }
    async Task<string> BiliStream(int ticket){
        long id;
        if(!long.TryParse(rooms[index].AbsolutePath.Trim('/'),out id)||id<=0)return null;
        var v=new WebView2{Size=new Size(400,300),Location=new Point(-500,0)};
        sourceView=v;screen.Controls.Add(v);
        try{
            await InitSite(v,true,true);
            if(ticket!=generation)return null;
            var done=new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            v.NavigationCompleted+=(s,e)=>done.TrySetResult(e.IsSuccess);
            v.Source=new Uri("https://api.live.bilibili.com/xlive/web-room/v2/index/getRoomPlayInfo?room_id="+id+"&qn=10000&platform=web&protocol=0,1&format=0,1,2&codec=0,1&dolby=5&panorama=1");
            if(await Task.WhenAny(done.Task,Task.Delay(7000))!=done.Task||!done.Task.Result||ticket!=generation)return null;
            const string pick=@"(()=>{
              if(location.hostname!=='api.live.bilibili.com')return '';
              const data=JSON.parse(document.querySelector('pre')?.textContent||document.body.innerText).data;
              const streams=data?.playurl_info?.playurl?.stream||[];
              const choices=streams.flatMap(s=>s.format.filter(f=>f.format_name==='flv').flatMap(f=>f.codec));
              const best=choices.sort((a,b)=>b.current_qn-a.current_qn||Number(b.codec_name==='avc')-Number(a.codec_name==='avc'))[0];
              if(!best)return '';
              const cdn=best.url_info.find(x=>x.host.startsWith('https://'));
              if(!cdn)return '';
              return best.current_qn+'|'+encodeURIComponent(cdn.host+best.base_url+cdn.extra);
            })()";
            var parts=(await v.ExecuteScriptAsync(pick)).Trim('"').Split('|');
            int quality;Uri stream;
            if(parts.Length!=2||!int.TryParse(parts[0],out quality)||!Uri.TryCreate(Uri.UnescapeDataString(parts[1]),UriKind.Absolute,out stream)
               ||stream.Scheme!="https"||!stream.Host.EndsWith(".bilivideo.com",StringComparison.OrdinalIgnoreCase))return null;
            TraceStream("bili qn="+quality);
            return stream.AbsoluteUri;
        }catch(Exception e){if(ticket==generation)TraceStream("bili "+e.GetType().Name);}
        finally{if(sourceView==v){sourceView=null;v.Dispose();}}
        return null;
    }
    WebView2 sourceView;
    async Task<string> OriginalStream(int ticket,bool first=false){
        var v=new WebView2{Size=new Size(1318,760),Location=new Point(-1400,0)};
        sourceView=v;screen.Controls.Add(v);
        try{
            await InitSite(v,true);
            if(ticket!=generation)return null;
            string stream=null;bool switched=false;
            v.CoreWebView2.WebResourceRequested+=(s,e)=>{
                Uri u;
                if(Uri.TryCreate(e.Request.Uri,UriKind.Absolute,out u)&&u.Scheme=="https"&&
                   u.AbsolutePath.EndsWith(".flv",StringComparison.OrdinalIgnoreCase)){
                    if(test)TraceStream("media host="+u.Host);
                    if(u.Host.EndsWith(".douyucdn.cn")||u.Host.EndsWith(".douyucdn2.cn")||u.Host.EndsWith(".douyu.com")){
                        // Only hand off an unused rendition. Reopening an active FLV ended after seconds.
                        if(!switched){switched=first||(stream!=null && stream!=u.AbsoluteUri);stream=u.AbsoluteUri;}
                        if(switched)e.Response=v.CoreWebView2.Environment.CreateWebResourceResponse(null,204,"No Content","");
                    }
                }
            };
            v.CoreWebView2.AddWebResourceRequestedFilter("*",CoreWebView2WebResourceContext.All);
            v.Source=new Uri(rooms[index].GetLeftPart(UriPartial.Path));
            for(int i=0;i<14&&ticket==generation;i++){
                await Task.Delay(1200);
                if(ticket!=generation)return null;
                if(!first&&!switched)await v.ExecuteScriptAsync(Probe);
                if(ticket!=generation)return null;
                if(switched){
                    TraceStream(first?"douyu fresh default":"douyu switched");
                    return stream;
                }
            }
            if(ticket!=generation)return null;
            TraceStream(stream==null?"douyu no FLV":"douyu single FLV");
            // A room may already be on its best quality. Acquire a fresh request
            // before the browser opens it, never reuse the active connection.
            if(!first&&stream!=null){
                sourceView=null;v.Dispose();
                return await OriginalStream(ticket,true);
            }
        }catch(Exception e){if(ticket==generation)TraceStream("source "+e.GetType().Name);}
        finally{if(sourceView==v){sourceView=null;v.Dispose();}}
        return null;
    }
    void CloseSite(){
        if(sourceView!=null){sourceView.Dispose();sourceView=null;}
        statsTimer.Stop();checking=false;
        var old=site;site=null;
        if(old!=null)old.Dispose();
        tone.Visible=true;sound.Visible=false;chatButton.Visible=true;
    }
    async Task PlaySite(int ticket){
        var v=new WebView2{Dock=DockStyle.Fill};
        site=v;screen.Controls.Add(v);v.BringToFront();chatButton.Visible=false;
        tone.Visible=false;sound.Text="声音 · 开";sound.Visible=true;
        await InitSite(v,false);
        if(ticket!=generation||v!=site)return;
        v.NavigationCompleted+=(s,e)=>{
            if(site==v&&!e.IsSuccess&&e.WebErrorStatus!=CoreWebView2WebErrorStatus.OperationCanceled)
                BeginInvoke(new Action(()=>{if(site==v)Retry("web-"+e.WebErrorStatus);}));
        };
        v.CoreWebView2.ProcessFailed+=(s,e)=>{
            if(site==v&&(e.ProcessFailedKind==CoreWebView2ProcessFailedKind.RenderProcessExited||e.ProcessFailedKind==CoreWebView2ProcessFailedKind.BrowserProcessExited))
                BeginInvoke(new Action(()=>{if(site==v)Retry("web-process");}));
        };
        // In tests the WebView itself stays muted, so the page follows normal playback.
        v.Source=new Uri(rooms[index].GetLeftPart(UriPartial.Path));
        lastProgress=previousAt=lifetime.ElapsedMilliseconds;previousFrames=-1;healthySince=-1;
        heading.Text="斗鱼官方 · 加载中";statsTimer.Start();
    }
    // Use the site's quality menu once per navigation. Keep account data in the browser.
    const string Probe=@"(()=>{
      const v=document.querySelector('#js-player-video video,.layout-Player-video video,.PlayerVideo video')||[...document.querySelectorAll('video')].sort((a,b)=>b.clientWidth-a.clientWidth)[0];
      if(!v||!v.videoWidth)return '0,0,0,0';
      const box=v.closest('#js-player-video,.layout-Player-video,.PlayerVideo');
      if(box&&!document.getElementById('air-player-style')){
        const style=document.createElement('style');style.id='air-player-style';
        style.textContent='html,body{overflow:hidden!important;background:black!important} .air-player{position:fixed!important;inset:0!important;margin:0!important;width:100vw!important;height:100vh!important;max-width:none!important;max-height:none!important;z-index:2147483000!important;background:black!important}';
        document.head.append(style);box.classList.add('air-player');window.dispatchEvent(new Event('resize'));
      }
      if(v.paused && !v.ended && !v.dataset.airPlayAttempt && v.readyState>=2){v.dataset.airPlayAttempt='1';v.play().catch(()=>{});}
      if(box && !window.airChosen && (window.airAttempts=(window.airAttempts||0)+1)<=12){
        box.dispatchEvent(new MouseEvent('mousemove',{bubbles:true,clientX:550,clientY:620}));
        const rate=document.querySelector('[class^=rate-]');
        if(rate){
          for(const t of ['mouseover','mouseenter'])rate.dispatchEvent(new MouseEvent(t,{bubbles:true}));
          const best=[...rate.querySelectorAll('li')].find(e=>/^原画/.test(e.textContent.trim()));
          if(best){
            window.airChosen=true;
            if(!best.className.includes('selected'))best.click();
            rate.dispatchEvent(new MouseEvent('mouseout',{bubbles:true,relatedTarget:box}));
          }
        }
      }
      if(!window.airSilent && v.dataset.airAudio!==v.currentSrc){
        v.dataset.airAudio=v.currentSrc;v.muted=false;if(!v.volume)v.volume=.5;
        if(v.paused)v.play().catch(()=>{});
      }
      return [v.videoWidth,v.videoHeight,v.getVideoPlaybackQuality().totalVideoFrames,+v.paused,+(v.muted||!v.volume)].join(',');
    })()";
    async Task SampleSite(){
        var v=site;if(v==null||checking)return;
        checking=true;
        try{
            var task=v.ExecuteScriptAsync(Probe);
            if(await Task.WhenAny(task,Task.Delay(6000))!=task){if(site==v)Retry("web-timeout");return;}
            if(site!=v)return;
            string result=(await task).Trim('"');
            string[] vals=result.Split(',');
            long now=lifetime.ElapsedMilliseconds,frames;
            int w,h;
            if(vals.Length==5&&int.TryParse(vals[0],out w)&&int.TryParse(vals[1],out h)&&long.TryParse(vals[2],out frames)&&w>0){
                sound.Text=vals[4]=="1"||v.CoreWebView2.IsMuted?"点击开声":"声音 · 开";
                if(vals[3]=="1"){lastProgress=now;previousFrames=-1;heading.Text="官方 · 点击画面播放";return;}
                if(frames>previousFrames){
                    long fps=previousFrames<0?0:(frames-previousFrames)*1000/Math.Max(1,now-previousAt);
                    heading.Text="官方 "+h+"p"+(fps>0?" · "+fps+" FPS":"");
                    if(healthySince<0){healthySince=now;TraceStream("official "+w+"x"+h);}
                    if(previousFrames>=0&&now-healthySince<22000)TraceStream("official "+w+"x"+h+" fps="+fps+" muted="+vals[4]);
                    if(now-healthySince>15000)failures=0;
                    lastProgress=now;
                }
                previousFrames=frames;previousAt=now;
            }
            if(now-lastProgress>(previousFrames<0?35000:18000))Retry("web-no-progress");
        }catch{if(site==v)Retry("web-error");}
        finally{if(site==v)checking=false;}
    }
}
