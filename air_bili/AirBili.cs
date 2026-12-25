using System;
using System.IO;
using System.Drawing;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Windows.Forms;
using System.Threading.Tasks;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.WinForms;

partial class AirBili:GuardedForm {
 [DllImport("user32",CharSet=CharSet.Unicode)] static extern int RegisterWindowMessage(string name);
 [DllImport("user32")] static extern IntPtr GetForegroundWindow();
 static readonly int Signal=RegisterWindowMessage("AirTouch.AirBili.v1");
 readonly WebView2 web=new WebView2{Dock=DockStyle.Fill};
 readonly List<string> ids=new List<string>();
 readonly ListBox list=new ListBox{Dock=DockStyle.Fill,DrawMode=DrawMode.OwnerDrawFixed,ItemHeight=208,IntegralHeight=false,BorderStyle=BorderStyle.None};
 readonly Dictionary<string,Bitmap> covers=new Dictionary<string,Bitmap>();
 void ClearCovers(){foreach(var img in covers.Values)img.Dispose();covers.Clear();}
 async void Cover(string id,string url){
  Uri u;
  if(!Uri.TryCreate(url,UriKind.Absolute,out u)||u.Scheme!="https"||!u.Host.EndsWith(".hdslb.com"))return;
  try{
   using(var client=new System.Net.WebClient()){
    client.Headers["Referer"]="https://www.bilibili.com/";
    var data=await client.DownloadDataTaskAsync(u);
    if(IsDisposed||(!ids.Contains(id)&&!items.Exists(x=>x.bvid==id))||covers.ContainsKey(id))return;
    using(var ms=new MemoryStream(data))
    using(var img=Image.FromStream(ms))covers[id]=new Bitmap(img,page=="stars"?360:640,360);
    list.Invalidate();side.Invalidate();if(check)Trace("covers="+covers.Count);
   }
  }catch(Exception e){Trace(e.GetType().Name);}
 }
 readonly Label status=new Label{Dock=DockStyle.Bottom,Height=64,TextAlign=ContentAlignment.MiddleCenter};
 readonly Panel bar=new Panel{Height=72,Dock=DockStyle.Top};
 readonly Label title=new Label{Dock=DockStyle.Fill,AutoEllipsis=true,TextAlign=ContentAlignment.MiddleLeft,UseMnemonic=false};
 readonly Color gold=Color.FromArgb(255,190,67),navy=Color.FromArgb(20,30,45);
 readonly bool check;
 int epoch;
 bool playing,full,ready;
 Rectangle old;
 FormWindowState state;
 static readonly string log=Path.Combine(AppDomain.CurrentDomain.BaseDirectory,"check.txt");
 void Trace(string s){if(check)File.AppendAllText(log,s+Environment.NewLine);}
 Button Btn(string text,int width,Action click){
  var b=new Button{Text=text,Width=width,FlatStyle=FlatStyle.Flat,BackColor=Color.FromArgb(36,53,78),Dock=DockStyle.Right,TabStop=false};
  b.FlatAppearance.BorderSize=0;b.Click+=(s,e)=>click();return b;
 }
 Button back,action,expand;
 AirBili(bool test){
  check=test||menuTest;ReadStars();Text="AirBili | AirTouch Lab";StartPosition=FormStartPosition.CenterScreen;
  var area=Screen.FromPoint(Cursor.Position).WorkingArea;
  ClientSize=new Size(Math.Min(1440,area.Width-60),Math.Min(968,area.Height-90));MinimumSize=new Size(720,480);BackColor=navy;ForeColor=Color.White;
  Font=new Font("Microsoft YaHei UI",25,FontStyle.Bold,GraphicsUnit.Pixel);
  back=Btn("‹  返回",125,()=>Act(4));back.Dock=DockStyle.Left;
  action=Btn("换一批",180,()=>{if(playing)Pause();else LoadShelf();});
  expand=Btn("全屏",110,()=>{if(playing){side.Hide();authors=false;if(items.Count>0)Rows(0);Full(!full);}else Act(3);});
  bar.Controls.AddRange(new Control[]{title,back,action,expand});
  list.BackColor=navy;
  list.Font=new Font("Microsoft YaHei UI",32,FontStyle.Bold,GraphicsUnit.Pixel);
  list.Resize+=(s,e)=>{
   int h=list.ClientSize.Height;
   if(h>=300)list.ItemHeight=Math.Min(250,h/(h>=760?4:h>=540?3:2));
  };
  list.DrawItem+=(s,e)=>{
   if(e.Index<0)return;
   bool active=(e.State&DrawItemState.Selected)!=0;
   Rectangle r=e.Bounds;r.Inflate(-16,-5);
   using(var brush=new SolidBrush(active?gold:Color.FromArgb(36,53,78)))e.Graphics.FillRectangle(brush,r);
   if(page!="creators"&&e.Index<ids.Count){
    int unit=Math.Min((r.Height-18)/9,r.Width/48);
    var thumb=new Rectangle(r.X+12,r.Y+(r.Height-unit*9)/2,unit*(page=="stars"?9:16),unit*9);
    Bitmap image;
    if(covers.TryGetValue(ids[e.Index],out image))e.Graphics.DrawImage(image,thumb);
    else e.Graphics.FillRectangle(Brushes.DarkSlateGray,thumb);
    r.X+=thumb.Width+36;r.Width-=thumb.Width+56;
   }
   var lines=list.Items[e.Index].ToString().Split('\n');
   if(lines.Length>1){
    TextRenderer.DrawText(e.Graphics,lines[1],Font,new Rectangle(r.X,r.Bottom-52,r.Width,44),active?navy:gold,TextFormatFlags.EndEllipsis|TextFormatFlags.NoPrefix);
    r.Height-=48;
   }
   TextRenderer.DrawText(e.Graphics,lines[0],list.Font,r,active?navy:Color.White,TextFormatFlags.VerticalCenter|TextFormatFlags.WordBreak|TextFormatFlags.EndEllipsis|TextFormatFlags.NoPrefix);
  };
  list.MouseUp+=(s,e)=>{int n=list.IndexFromPoint(e.Location);if(n<0)return;if(e.Button==MouseButtons.Right)RemoveStar(n);else if(e.Button==MouseButtons.Left){list.SelectedIndex=n;Act(3);}};
  Controls.AddRange(new Control[]{list,web,bar,status});InitSide();Shelf();
  Shown+=async(s,e)=>{
   try{
    if(check){File.WriteAllText(log,"");Opacity=0;}
    var folder=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"AirLive",check&&Array.IndexOf(Environment.GetCommandLineArgs(),"--account")<0?"AirBili-test":"Bilibili");
    var env=await CoreWebView2Environment.CreateAsync(null,folder,new CoreWebView2EnvironmentOptions("--autoplay-policy=no-user-gesture-required"));
    await web.EnsureCoreWebView2Async(env);
    var core=web.CoreWebView2;
    core.Settings.AreHostObjectsAllowed=false;core.Settings.IsWebMessageEnabled=false;core.IsMuted=true;
    core.PermissionRequested+=(a,b)=>b.State=CoreWebView2PermissionState.Deny;
    core.NewWindowRequested+=(a,b)=>b.Handled=true;
    core.NavigationStarting+=(a,b)=>{
     Uri u;if(b.Uri!="about:blank"&&(!Uri.TryCreate(b.Uri,UriKind.Absolute,out u)||u.Scheme!="https"||(u.Host!="space.bilibili.com"&&u.Host!="www.bilibili.com"&&u.Host!="player.bilibili.com")))b.Cancel=true;
    };
    ready=true;if(menuTest){MainMenu();Browse(2);Browse(3);}else if(page=="home")LoadShelf();
   }catch(Exception ex){Error(ex.GetType().Name);}
  };
 }
 void Shelf(){
  playing=false;back.Visible=page!="main";expand.Hide();action.Visible=page=="home";action.Text="换一批";list.Show();status.Show();list.BringToFront();list.Focus();
  title.Text="    AIR BILI    /    "+heading;title.ForeColor=gold;
  status.Text=page=="main"?"下挥  下一项       捏合  进入       连续左拨两次  退出":"下挥  下一项       捏合  确认       左拨  返回"+(page=="stars"?"       右键  移除":"");
 }
 void Error(string reason){Trace(reason);status.Text="加载失败，请点击换一批";if(check)Close();}
 async void LoadShelf(){
  if(!ready||playing)return;
  ResetPage("home","首页推荐");home.Clear();homeIndex=homeTop=0;int ticket=epoch;status.Text="正在加载首页推荐…";
  try{
   web.CoreWebView2.IsMuted=true;
   web.CoreWebView2.Navigate("https://www.bilibili.com/");
   for(int i=0;i<38;i++){
    await Task.Delay(450);if(ticket!=epoch)return;
    if(i==17){status.Text="首页暂未返回，正在加载热门视频…";web.CoreWebView2.Navigate("https://www.bilibili.com/v/popular/all");continue;}
    if(check&&(i==8||i==26))Trace(await web.ExecuteScriptAsync("[location.pathname,document.links.length,document.querySelectorAll('a[href*=BV]').length]"));
    string raw=(await web.ExecuteScriptAsync(@"(()=>{
      if(location.hostname!=='www.bilibili.com'||location.pathname.includes('/video/'))return '';
      const seen=new Set(),out=[];
      for(const a of document.querySelectorAll('a[href*=""BV""]')){
       const id=a.href.match(/\/video\/(BV[a-zA-Z0-9]{10})/);
       const t=(a.title||a.innerText||'').trim();
       if(!id||!t||seen.has(id[1])||(!a.title&&a.querySelector('img')))continue;
       const img=[...document.querySelectorAll('a[href*='+id[1]+'] img')].find(x=>x.width>90||x.closest('picture'));
       let src=img?.getAttribute('data-src')||img?.currentSrc||img?.src||'';
       if(src.startsWith('//'))src='https:'+src;
       src=src.split('@')[0].split('?')[0];
       const card=a.closest('.bili-video-card,.video-card,.video-card-reco,.popular-video-card')||a.parentElement.parentElement.parentElement;
       const owner=card.querySelector('a[href*=""space.bilibili.com/""]');
       const uid=owner?.href.match(/space\.bilibili\.com\/(?:zh-Hans\/)?(\d+)/)?.[1]||'';
       const nick=(card.querySelector('.bili-video-card__info--author,.up-name__text,.up-name')?.innerText||owner?.title||owner?.innerText||'').trim().split('\n')[0];
       seen.add(id[1]);out.push(id[1]+'|'+encodeURIComponent(t.replace(/\s+/g,' ').slice(0,150))+'|'+encodeURIComponent(src?src+'@640w_360h_1c.jpg':'')+'|'+uid+'|'+encodeURIComponent(nick));
       if(out.length===6)break;
      }
      return out.join(';');
    })()")).Trim('"');
    if(ticket!=epoch)return;
    if(!raw.StartsWith("BV")||i<32&&raw.Split(';').Length<5)continue;
    home.AddRange(raw.Split(';'));heading=homeHeading=i>17?"热门视频":"首页推荐";
    Videos();Trace("count="+ids.Count);
    if(menuTest){Trace("authors="+home.FindAll(r=>Field(r,3)!=""&&Field(r,4)!="").Count);list.SelectedIndex=ids.Count+1;Browse(3);Trace("creators="+ids.Count);Browse(4);list.SelectedIndex=4;Browse(4);Browse(3);Trace("home return="+list.SelectedIndex);Close();return;}
    if(check){if(ids.Count>1)Act(2);Act(3);}return;
   }
   Error("empty");
  }catch(Exception e){if(ticket==epoch)Error(e.GetType().Name);}
 }
 const string Video=@"(()=>{
  const v=document.querySelector('video,bwp-video');
  if(!v)return '';
  if(!location.pathname.includes('/video/'))return '';
  const web=document.querySelector('.bpx-player-ctrl-web,[aria-label=网页全屏],[title=网页全屏]');
  const box=v.closest('.bpx-player-container')||v;
  const r=box.getBoundingClientRect();
  const wide=innerWidth>0&&innerHeight>0&&Math.abs(r.left)<12&&Math.abs(r.top)<12&&
    Math.abs(r.width-innerWidth)<20&&Math.abs(r.height-innerHeight)<20;
  const now=performance.now();
  const entered=box.matches('[data-screen=web],[data-screen=full]')||
    /退出网页全屏/.test([web?.title,web?.getAttribute('aria-label'),web?.innerText].join(' '));
  if(!wide&&!entered&&web&&r.width>0&&r.height>0&&now>=(window.airRetry||0)){
   window.airRetry=now+1500;web.click();
  }
  if(!v.paused&&v.readyState>=2)window.airStarted=true;
  if(!window.airStarted&&v.paused&&v.readyState>=2&&!v.ended&&(window.airPlay=(window.airPlay||0)+1)<=3){
   const play=document.querySelector('.bpx-player-ctrl-play');
   if(play&&window.airPlay===2)play.click();else v.play().catch(()=>{});
  }
  return [v.videoWidth,v.videoHeight,+wide,v.clientWidth,v.clientHeight,innerWidth,innerHeight,+v.paused,v.readyState].join(',');
 })()";
 void Play(int index){PlayVideo(ids[index],list.Items[index].ToString().Split('\n')[0]);}
 async void PlayVideo(string id,string label){
  int ticket=++epoch;ClearSide();current=id;playing=true;title.Text="  "+label;title.ForeColor=Color.White;
  list.Hide();status.Hide();back.Show();expand.Show();action.Show();action.Text="暂停 / 播放";web.BringToFront();
  try{
   web.CoreWebView2.IsMuted=check;
   web.CoreWebView2.Navigate("https://www.bilibili.com/video/"+id+"/?autoplay=1");WatchEnd(ticket);
   int stable=0;bool started=false;
   for(int i=0;i<45;i++){
    await Task.Delay(450);if(ticket!=epoch)return;
    string info=(await web.ExecuteScriptAsync(Video)).Trim('"');
    if(ticket!=epoch)return;
    var parts=info.Split(',');
    if(check&&i%8==0)Trace(info+await web.ExecuteScriptAsync("[document.hasFocus(),document.visibilityState,document.querySelector('.bpx-player-ctrl-quality-result')?.innerText,document.querySelector('.bpx-player-container')?.innerText.includes('登录 免费享高清视频')]"));
    if(parts.Length==9&&parts[7]=="0"&&parts[8]!="0"&&parts[8]!="1")started=true;
    stable=parts.Length==9&&parts[2]=="1"?stable+1:0;
    if(stable>=3&&started){
     Trace(info);
     if(check){
      Act(3);await Task.Delay(3000);Trace(await web.ExecuteScriptAsync(Video));await Task.Delay(1600);Trace(await web.ExecuteScriptAsync(Video));Act(3);Act(4);Trace("back="+!playing);Close();
     }
     return;
    }
   }
   Trace("video timeout");if(check)Close();else title.Text=stable<3?"  未能铺满窗口，请点击播放器的网页全屏":"  请点击播放或返回列表重试";
  }catch(Exception e){if(ticket==epoch){Trace(e.GetType().Name);if(check)Close();else Act(4);}}
 }
 async void Pause(){try{await web.ExecuteScriptAsync("(()=>{window.airStarted=true;const p=document.querySelector('.bpx-player-ctrl-play');if(p)return p.click();const v=document.querySelector('video,bwp-video');if(v)v.paused?v.play():v.pause()})()");}catch{}}
 void Full(bool value){
  full=value;
  if(full){state=WindowState;old=state==FormWindowState.Normal?Bounds:RestoreBounds;var bounds=Screen.FromControl(this).Bounds;WindowState=FormWindowState.Normal;FormBorderStyle=FormBorderStyle.None;bar.Hide();Bounds=bounds;}
  else{FormBorderStyle=FormBorderStyle.Sizable;Bounds=old;WindowState=state;bar.Show();}
 }
 void Act(int code){
  if(!playing)Browse(code);else if(side.Visible)SideAct(code);else if(code==3)Full(!full);
  else if(code==2){if(!full)OpenSide();}
  else if(code==4){
   if(full)return;
   ++epoch;ClearSide();web.CoreWebView2.IsMuted=true;web.CoreWebView2.Navigate("about:blank");Shelf();
  }
 }
 protected override void WndProc(ref Message m){
  if(Signal!=0&&m.Msg==Signal){if(GetForegroundWindow()==Handle){Gesture((int)m.WParam,!playing&&page=="main",Act);}return;}base.WndProc(ref m);
 }
 protected override bool ProcessCmdKey(ref Message m,Keys k){
  if(full&&k==Keys.Escape){Full(false);return true;}
  if(k==Keys.Down||k==Keys.Enter||k==Keys.Escape){Act(k==Keys.Down?2:k==Keys.Enter?3:4);return true;}return base.ProcessCmdKey(ref m,k);
 }
 protected override void OnFormClosing(FormClosingEventArgs e){epoch++;ClearCovers();base.OnFormClosing(e);}
 [STAThread]static void Main(string[] args){Application.EnableVisualStyles();Application.Run(new AirBili(Array.IndexOf(args,"--check")>=0));}
}
