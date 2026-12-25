using System;
using System.Collections.Generic;
using System.Drawing;
using System.Threading.Tasks;
using System.Windows.Forms;
using System.Web.Script.Serialization;

partial class AirBili {
 class Feed { public Item[] data{get;set;} }
 class Item { public string bvid{get;set;} public string pic{get;set;} public string title{get;set;} public CreatorInfo owner{get;set;} }
 class CreatorInfo { public string mid{get;set;} public string name{get;set;} }
 readonly HashSet<string> requested=new HashSet<string>();
 readonly List<Item> items=new List<Item>();
 readonly ListBox side=new ListBox{Dock=DockStyle.Right,DrawMode=DrawMode.OwnerDrawFixed,IntegralHeight=false,BorderStyle=BorderStyle.None,Visible=false};
 string current;
 bool authors,loading,saving;
 void InitSide(){
  side.BackColor=navy;side.Font=new Font("Microsoft YaHei UI",21,FontStyle.Bold,GraphicsUnit.Pixel);
  Controls.Add(side);side.BringToFront();bar.SendToBack();
  Resize+=(s,e)=>side.Width=Math.Max(300,ClientSize.Width*35/100);
  side.Width=Math.Max(300,ClientSize.Width*35/100);
  side.Resize+=(s,e)=>side.ItemHeight=Math.Max(94,Math.Min(190,side.Height/4));
  side.DrawItem+=(s,e)=>{
   if(e.Index<0||e.Index>=side.Items.Count)return;
   bool selected=(e.State&DrawItemState.Selected)!=0;
   var r=e.Bounds;r.Inflate(-5,-4);
   using(var b=new SolidBrush(selected?gold:Color.FromArgb(36,53,78)))e.Graphics.FillRectangle(b,r);
   r.Inflate(-10,-5);
   if(!authors&&e.Index<items.Count){
    for(int i=e.Index;i<Math.Min(items.Count,e.Index+3);i++)RequestCover(items[i]);
    Bitmap img;int w=r.Width*38/100,h=w*9/16;
    if(covers.TryGetValue(items[e.Index].bvid,out img))e.Graphics.DrawImage(img,r.X,r.Y+(r.Height-h)/2,w,h);
    r.X+=w+10;r.Width-=w+10;
   }
   TextRenderer.DrawText(e.Graphics,side.Items[e.Index].ToString(),side.Font,r,selected?navy:Color.White,TextFormatFlags.WordBreak|TextFormatFlags.VerticalCenter|TextFormatFlags.EndEllipsis|TextFormatFlags.NoPrefix);
  };
  side.MouseUp+=(s,e)=>{int n=side.IndexFromPoint(e.Location);if(n>=0&&e.Button==MouseButtons.Left){side.SelectedIndex=n;SideAct(3);}};
 }
 void RequestCover(Item it){
  if(!covers.ContainsKey(it.bvid)&&it.pic!=null&&requested.Add(it.bvid))
   Cover(it.bvid,it.pic.Replace("http://","https://").Split('@')[0]+"@640w_360h_1c.jpg");
 }
 void ClearSide(){
  requested.Clear();
  side.Hide();authors=loading=saving=false;
  foreach(var it in items)if(!ids.Contains(it.bvid)&&covers.ContainsKey(it.bvid)){covers[it.bvid].Dispose();covers.Remove(it.bvid);}
  items.Clear();side.Items.Clear();
 }
 void Rows(int selected){
  side.Items.Clear();
  foreach(var it in items)side.Items.Add(authors?(Starred(it.owner.mid)?"✓  ":"＋  ")+it.owner.name:"UP · "+it.owner.name+"\n"+it.title);
  side.Items.Add(items.Count==0?"加载失败，捏合重试":authors?"‹  返回相关推荐":"＋  收藏推荐 UP 主");
  side.SelectedIndex=Math.Min(selected,side.Items.Count-1);
 }
 async void OpenSide(){
  if(full)Full(false);
  side.Show();web.BringToFront();if(GetForegroundWindow()==Handle)side.Focus();
  if(loading||items.Count>0)return;
  loading=true;int ticket=epoch;
  side.Items.Clear();side.Items.Add("正在加载相关推荐…");
  try{
   using(var client=new System.Net.WebClient()){
    client.Encoding=System.Text.Encoding.UTF8;client.Headers["Referer"]="https://www.bilibili.com/";
    string data=await client.DownloadStringTaskAsync("https://api.bilibili.com/x/web-interface/archive/related?bvid="+current);
    if(epoch!=ticket)return;
    foreach(var it in new JavaScriptSerializer().Deserialize<Feed>(data).data){
     if(it.owner==null||it.bvid==current||!System.Text.RegularExpressions.Regex.IsMatch(it.bvid??"","^BV[a-zA-Z0-9]{10}$")||items.Exists(x=>x.bvid==it.bvid))continue;
     items.Add(it);
    }
   }
  }catch(Exception e){Trace(e.GetType().Name);}
  if(epoch!=ticket)return;
  loading=false;Rows(0);
  foreach(var it in items.GetRange(0,Math.Min(6,items.Count)))RequestCover(it);
 }
 async void SideAct(int code){
  if(code==4){if(authors){authors=false;Rows(0);}else side.Hide();return;}
  if(loading||saving)return;
  int n=side.SelectedIndex;
  if(code==2){side.SelectedIndex=(n+1)%side.Items.Count;return;}
  if(code!=3||n<0)return;
  if(items.Count==0){OpenSide();return;}
  if(n==items.Count){authors=!authors;Rows(0);return;}
  var it=items[n];
  if(!authors){PlayVideo(it.bvid,it.title);return;}
  if(Starred(it.owner.mid)||Uid(it.owner.mid)!=it.owner.mid)return;
  int ticket=epoch;saving=true;
  try{
   string entry=await Card(it.owner.mid);
   if(epoch!=ticket||!authors||!side.Visible)return;
   if(!Save(new List<string>(stars){entry}))throw new Exception();
   Rows(n);
  }catch{if(ticket==epoch&&authors)side.Items[n]="保存失败，捏合重试";}
  finally{if(ticket==epoch)saving=false;}
 }
 async void WatchEnd(int ticket){
  while(ticket==epoch&&playing){
   await Task.Delay(650);if(ticket!=epoch)return;
   try{
    string done=await web.ExecuteScriptAsync(@"(()=>{
     if(!location.pathname.includes('/video/$ID'))return false;
     const v=document.querySelector('video,bwp-video');
     if(!v)return false;
     if(v!==window.airWatched){
      window.airWatched=v;
      v.addEventListener('ended',()=>window.airFinished=true);
     }
     const end=v.ended||window.airFinished;
     window.airFinished=false;
     if(!end){window.airHandled=false;return false;}
     if(window.airHandled)return false;
     window.airHandled=true;return true;
    })()".Replace("$ID",current));
    if(ticket==epoch&&done=="true")OpenSide();
   }catch{if(IsDisposed)return;}
  }
 }
}
