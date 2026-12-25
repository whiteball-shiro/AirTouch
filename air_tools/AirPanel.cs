using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Runtime.InteropServices;
using System.Text;
using System.Windows.Forms;

class AirPanel:GuardedForm {
#if WINDOW
 const string App="AirWindow";
 static readonly bool WindowsOnly=true;
#else
 const string App="AirControl";
 static readonly bool WindowsOnly=false;
#endif
 delegate bool Visit(IntPtr w,IntPtr arg);
 [DllImport("user32")] static extern bool EnumWindows(Visit fn,IntPtr arg);
 [DllImport("user32")] static extern bool IsWindowVisible(IntPtr w);
 [DllImport("user32")] static extern bool IsIconic(IntPtr w);
 [DllImport("user32")] static extern bool ShowWindowAsync(IntPtr w,int n);
 [DllImport("user32")] static extern bool SetForegroundWindow(IntPtr w);
 [DllImport("user32")] static extern IntPtr GetForegroundWindow();
 [DllImport("user32")] static extern int GetWindowLong(IntPtr w,int n);
 [DllImport("user32")] static extern IntPtr GetWindow(IntPtr w,int n);
 [DllImport("user32")] static extern uint GetWindowThreadProcessId(IntPtr w,out int pid);
 [DllImport("user32",CharSet=CharSet.Unicode)] static extern int GetWindowText(IntPtr w,StringBuilder b,int n);
 [DllImport("user32",CharSet=CharSet.Unicode)] static extern int RegisterWindowMessage(string name);
 [DllImport("user32")] static extern bool PostMessage(IntPtr w,int msg,IntPtr a,IntPtr b);
 [DllImport("user32")] static extern void keybd_event(byte k,byte scan,uint flags,UIntPtr info);
 [DllImport("dwmapi")] static extern int DwmGetWindowAttribute(IntPtr w,int a,out int n,int size);
 static readonly int signal=RegisterWindowMessage("AirTouch."+App+".v1");
 class Entry {public IntPtr w; public int pid; public string name,title;}
 List<Entry> wins=new List<Entry>();
 string[] rows;
 string page,caption,hint="";
 int index,first,previous;
 Entry target;
 const int top=91,step=57,limit=8;
 static string TitleOf(IntPtr w){var b=new StringBuilder(512);GetWindowText(w,b,512);return b.ToString().Trim();}
 void Scan(){
  wins.Clear();
  EnumWindows(delegate(IntPtr w,IntPtr arg){
   int cloaked,pid;
   if(w==Handle||!IsWindowVisible(w)||(GetWindowLong(w,-20)&0x80)!=0||
      (GetWindow(w,4)!=IntPtr.Zero&&(GetWindowLong(w,-20)&0x40000)==0)||
      (DwmGetWindowAttribute(w,14,out cloaked,4)==0&&cloaked!=0))return true;
   string title=TitleOf(w);if(title.Length==0||title=="Program Manager")return true;
   GetWindowThreadProcessId(w,out pid);
   try{using(var p=Process.GetProcessById(pid)){
    string name=p.ProcessName;
    if(name=="SAO Utils"||name=="AirControl"||name=="AirWindow"||name=="ShellExperienceHost")return true;
    wins.Add(new Entry{w=w,pid=pid,name=name,title=title});
   }}catch(Exception){}
   return true;
  },IntPtr.Zero);
 }
 void ShowPage(string id,string label,params string[] items){
  page=id;caption=label;rows=items;first=index=0;hint="";Invalidate();
 }
 void Home(){
  if(WindowsOnly){WindowsList(false);return;}
  ShowPage("home","系统控制","音量调节","静音 / 恢复","播放 / 暂停","下一首","上一首","切换窗口","关闭窗口…","睡眠…");
  index=previous;
 }
 void WindowsList(bool remove){
  Scan();
  var names=wins.ConvertAll(x=>x.name+"   ·   "+x.title);
  if(names.Count==0)names.Add("没有可操作窗口，捏合刷新");
  ShowPage(remove?"close":"switch",remove?"选择要关闭的窗口":"切换窗口",names.ToArray());
 }
 AirPanel(){
  Text=App+" | AirTouch Lab";DoubleBuffered=true;BackColor=Color.FromArgb(20,30,45);
  FormBorderStyle=FormBorderStyle.FixedSingle;MaximizeBox=false;StartPosition=FormStartPosition.CenterScreen;
  AutoScaleMode=AutoScaleMode.None;ClientSize=new Size(660,610);
  Shown+=(s,e)=>{Home();Activate();};
 }
 void MoveBy(int n){
  index=(index+n+rows.Length)%rows.Length;
  first=Math.Max(0,Math.Min(index,Math.Max(first,index-limit+1)));hint="";Invalidate();
 }
 static void Media(int key){
  keybd_event((byte)key,0,1,UIntPtr.Zero);keybd_event((byte)key,0,3,UIntPtr.Zero);
 }
 bool Valid(Entry item){
  int pid;GetWindowThreadProcessId(item.w,out pid);
  return pid==item.pid&&IsWindowVisible(item.w)&&TitleOf(item.w).Length>0;
 }
 void Act(int cmd){
  if(rows==null)return;
  if(cmd==2){MoveBy(1);return;}
  if(cmd==4){
   if(page=="home"||WindowsOnly){Close();return;}
   if(page=="confirm")WindowsList(true);else Home();return;
  }
  if(cmd!=3)return;
  switch(page){
   case "home":
    previous=index;
    if(index==0)ShowPage("volume","音量调节","提高音量  +","降低音量  −","静音 / 恢复");
    else if(index<5){Media(new int[]{0,173,179,176,177}[index]);hint="已发送操作";}
    else if(index<7)WindowsList(index==6);
    else ShowPage("sleep","让电脑进入睡眠？","取消","确认睡眠");
    break;
   case "volume":Media(new int[]{175,174,173}[index]);break;
   case "switch":case "close":
    if(wins.Count==0||!Valid(wins[index])){WindowsList(page=="close");return;}
    target=wins[index];
    if(page=="close"){ShowPage("confirm","关闭  "+target.title,"取消","确认关闭");return;}
    if(IsIconic(target.w))ShowWindowAsync(target.w,9);
    if(SetForegroundWindow(target.w))Close();else hint="未能切换，请重试";
    break;
   case "confirm":
    if(index==0){WindowsList(true);return;}
    bool sent=Valid(target)&&TitleOf(target.w)==target.title&&PostMessage(target.w,16,IntPtr.Zero,IntPtr.Zero);
    Home();hint=sent?"已请求关闭":"窗口已变化，请重新选择";break;
   case "sleep":
    bool sleep=index==1;Home();
    if(sleep&&!Application.SetSuspendState(PowerState.Suspend,false,false))hint="未能进入睡眠";
    break;
  }
  Invalidate();
 }
 protected override void WndProc(ref Message m){
  if(signal!=0&&m.Msg==signal){if(GetForegroundWindow()==Handle)Gesture((int)m.WParam,page=="home"||WindowsOnly,Act);return;}
  base.WndProc(ref m);
 }
 protected override void OnKeyDown(KeyEventArgs e){
  if(e.KeyCode==Keys.Down)Act(2);else if(e.KeyCode==Keys.Enter)Act(3);
  else if(e.KeyCode==Keys.Escape)Act(4);else if(e.KeyCode==Keys.F5&&WindowsOnly)Home();
 }
 protected override void OnMouseDown(MouseEventArgs e){
  if(e.Button==MouseButtons.Right){Act(4);return;}
  if(rows==null||e.Y<top||e.Y>=top+limit*step||e.X<20||e.X>640)return;
  int i=first+(e.Y-top)/step;if(i<rows.Length){index=i;Act(3);}
 }
 protected override void OnMouseWheel(MouseEventArgs e){if(rows!=null)MoveBy(e.Delta<0?1:-1);}
 static void Label(Graphics g,string text,int x,int y,int width,int size,Color c){
  using(var f=new Font("Microsoft YaHei UI",size,FontStyle.Bold,GraphicsUnit.Pixel))
   TextRenderer.DrawText(g,text,f,new Rectangle(x,y,width,38),c,TextFormatFlags.VerticalCenter|TextFormatFlags.SingleLine|TextFormatFlags.EndEllipsis|TextFormatFlags.NoPrefix);
 }
 protected override void OnPaint(PaintEventArgs e){
  if(rows==null)return;
  var g=e.Graphics;Color accent=Color.FromArgb(255,190,67),dim=Color.FromArgb(172,197,220);
  Label(g,App.ToUpperInvariant(),22,2,380,15,accent);
  Label(g,caption,22,36,530,25,Color.White);Label(g,(index+1)+" / "+rows.Length,555,36,95,17,dim);
  for(int i=first;i<Math.Min(first+limit,rows.Length);i++){
   int y=top+(i-first)*step;bool active=i==index;
   using(var brush=new SolidBrush(active?accent:Color.FromArgb(36,53,78)))g.FillRectangle(brush,20,y,620,52);
   Label(g,(i+1).ToString("00"),32,y+7,48,16,active?BackColor:dim);
   Label(g,rows[i],83,y+7,548,20,active?BackColor:Color.White);
  }
  Label(g,hint.Length>0?hint:"下挥  下一项       捏合  确认       左拨  "+(WindowsOnly||page=="home"?"退出":"返回"),22,557,610,16,dim);
 }
 [STAThread] static void Main(){
  Application.EnableVisualStyles();Application.Run(new AirPanel());
 }
}
