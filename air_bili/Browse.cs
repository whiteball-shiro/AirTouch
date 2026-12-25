using System;
using System.Collections.Generic;
using System.IO;
using System.Text.RegularExpressions;
using System.Threading.Tasks;
using System.Windows.Forms;

partial class AirBili {
 string page="home",author="",heading="首页推荐";
 int homeIndex,homeTop,starIndex,starTop,section,offset;
 readonly bool menuTest=Array.IndexOf(Environment.GetCommandLineArgs(),"--check-menu")>=0;
 readonly List<string> stars=new List<string>(),uploads=new List<string>(),home=new List<string>();
 static readonly string file=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"AirBili","stars.txt");
 static string Field(string row,int i){return Uri.UnescapeDataString(row.Split('|')[i]);}
 static string Uid(string input){
  return Regex.Match(input.Trim(),@"^(?:(?:https?://)?space\.bilibili\.com/)?([1-9]\d{0,19})(?:[/?#].*)?$",RegexOptions.IgnoreCase).Groups[1].Value;
 }
 void ReadStars(){
  if(menuTest)return;
  try{if(File.Exists(file))foreach(string s in File.ReadAllLines(file)){
   if(s.Split('|').Length==3&&Uid(Field(s,0))==Field(s,0)&&Field(s,0)!="")stars.Add(s);
  }}catch{readFailed=true;}
 }
 bool readFailed;
 bool Save(List<string> rows){
  if(menuTest||readFailed)return false;
  try{
   Directory.CreateDirectory(Path.GetDirectoryName(file));
   File.WriteAllLines(file+".tmp",rows);
   if(File.Exists(file))File.Replace(file+".tmp",file,null);else File.Move(file+".tmp",file);
   stars.Clear();stars.AddRange(rows);return true;
  }catch{status.Text="保存失败，原列表已保留";return false;}
 }
 void ResetPage(string key,string name){
  ++epoch;page=key;heading=name;ids.Clear();ClearCovers();list.Items.Clear();
  if(ready){web.CoreWebView2.IsMuted=true;web.CoreWebView2.Navigate("about:blank");}
  Shelf();
 }
 void Restore(int n,int top){
  list.SelectedIndex=Math.Max(0,Math.Min(n,list.Items.Count-1));
  list.TopIndex=Math.Max(0,Math.Min(top,list.SelectedIndex));
 }
 void MainMenu(){
  if(page=="home"){homeIndex=list.SelectedIndex;homeTop=list.TopIndex;}
  ResetPage("main","主菜单");
  list.Items.AddRange(new object[]{"    01     首页推荐","    02     我的最爱"});
  list.SelectedIndex=section;
 }
 void Stars(){
  ResetPage("stars","我的最爱");
  foreach(string row in stars){
   string id=Field(row,0);ids.Add(id);list.Items.Add(Field(row,1));Cover(id,Field(row,2));
  }
  list.Items.Add("    ＋     添加 UP 主");Restore(starIndex,starTop);
  if(readFailed)status.Text="无法读取最爱列表，已暂停写入";
 }
 void RemoveStar(int n){
  if(page!="stars"||n<0||n>=stars.Count)return;
  if(MessageBox.Show(this,"从我的最爱移除 "+Field(stars[n],1)+"？","AirBili",MessageBoxButtons.YesNo)!=DialogResult.Yes)return;
  var rows=new List<string>(stars);rows.RemoveAt(n);starIndex=n;starTop=list.TopIndex;if(Save(rows))Stars();
 }
 void AddStar(){
  using(var dialog=new Form{Text="添加 UP 主",Width=640,Height=200,StartPosition=FormStartPosition.CenterParent,Font=Font,MaximizeBox=false,MinimizeBox=false}){
   var input=new TextBox{Dock=DockStyle.Top};
   var ok=new Button{Text="查找",Dock=DockStyle.Bottom,Height=52,DialogResult=DialogResult.OK};
   dialog.Controls.Add(input);dialog.Controls.Add(new Label{Text="粘贴 B 站个人空间链接或输入 UID",Dock=DockStyle.Top,Height=48});
   dialog.Controls.Add(ok);dialog.AcceptButton=ok;
   if(dialog.ShowDialog(this)!=DialogResult.OK)return;
   string id=Uid(input.Text);
   if(id==""){status.Text="请输入数字 UID 或 space.bilibili.com 个人空间链接";return;}
   if(ids.Contains(id)){list.SelectedIndex=ids.IndexOf(id);status.Text="这位 UP 主已经在我的最爱中";return;}
   Fetch(id,true);
  }
 }
 void Videos(){
  bool up=page=="uploads";
  ResetPage(page,up?author+"   /   第 "+(offset/6+1)+" 页":heading);
  var rows=up?uploads:home;int start=up?offset:0;
  for(int n=start;n<Math.Min(start+6,rows.Count);n++){
   string row=rows[n],id=Field(row,0);ids.Add(id);
   list.Items.Add((n+1).ToString("00")+"     "+Field(row,1)+(!up&&Field(row,4)!=""?"\nUP   "+Field(row,4):""));Cover(id,Field(row,2));
  }
  if(!up){list.Items.Add("↻     换一批");list.Items.Add("    ＋     收藏本页 UP 主");}
  else{
   if(start+6<rows.Count)list.Items.Add("    下一页   ›");
   if(start>0)list.Items.Add("    ‹   上一页");
   if(rows.Count==0)list.Items.Add("    暂未取得投稿，捏合重试");
  }
  Restore(up?0:homeIndex,up?0:homeTop);
 }
 void Browse(int code){
  int n=list.SelectedIndex;
  if(code==4){
   if(page=="creators")ToHome();else if(page=="main")Close();
   else if(page=="uploads"||page=="lookup")Stars();
   else{if(page=="stars"){starIndex=n;starTop=list.TopIndex;}MainMenu();}
   return;
  }
  if(!ready||page=="lookup")return;
  if(code==2){if(page=="creators"||page=="stars")++epoch;if(list.Items.Count>0)list.SelectedIndex=(n+1)%list.Items.Count;return;}
  if(code!=3)return;
  if(page=="main"){
   section=n;if(n==1)Stars();else if(home.Count==0)LoadShelf();else{page="home";heading=homeHeading;Videos();}
  }else if(page=="stars"){
   starIndex=n;starTop=list.TopIndex;
   if(n==ids.Count)AddStar();else if(n>=0){author=Field(stars[n],1);Fetch(ids[n],false);}
  }else if(page=="creators"){if(n>=0)Fetch(ids[n],true);}
  else if(page=="home"&&n==ids.Count+1)Creators();
  else if(n>=0&&n<ids.Count)Play(n);
  else if(page=="home")LoadShelf();
  else if(uploads.Count==0){if(n>=0)Fetch(Field(stars[starIndex],0),false);}
  else{offset+=list.Items[n].ToString().Contains("下一页")?6:-6;Videos();}
 }
 string homeHeading="首页推荐";
 readonly Dictionary<string,string[]> recent=new Dictionary<string,string[]>();
 bool Starred(string uid){return stars.Exists(r=>r.StartsWith(uid+"|"));}
 void Creators(){
  homeIndex=0;homeTop=0;
  ResetPage("creators","收藏本页 UP 主");
  foreach(var row in home){
   string uid=Field(row,3);
   if(uid==""||ids.Contains(uid))continue;
   ids.Add(uid);list.Items.Add("    "+Field(row,4)+(Starred(uid)?"    ✓ 已收藏":"    ＋"));
  }
  if(ids.Count>0)list.SelectedIndex=0;
  status.Text=ids.Count==0?"本页未读到 UP 主，左拨返回":"下挥  下一位       捏合  加入我的最爱       左拨  返回";
 }
 void ToHome(){page="home";heading=homeHeading;Videos();}
 async Task<string> Card(string uid){
  using(var client=new System.Net.WebClient()){
   client.Encoding=System.Text.Encoding.UTF8;
   client.Headers["Referer"]="https://www.bilibili.com/";
   string json=await client.DownloadStringTaskAsync("https://api.bilibili.com/x/web-interface/card?mid="+uid);
   var result=new System.Web.Script.Serialization.JavaScriptSerializer().DeserializeObject(json) as Dictionary<string,object>;
   var data=(Dictionary<string,object>)result["data"];
   var card=(Dictionary<string,object>)data["card"];
   if(card["mid"].ToString()!=uid)throw new InvalidDataException();
   string url=card["face"].ToString().Replace("http://","https://").Split('@')[0];
   return uid+"|"+Uri.EscapeDataString(card["name"].ToString())+"|"+Uri.EscapeDataString(url+"@180w_180h_1c.jpg");
  }
 }
 async void Fetch(string uid,bool adding){
  if(adding){
   bool fromHome=page=="creators";
   if(Starred(uid)){status.Text="已经在我的最爱中";return;}
   int request=++epoch;status.Text="正在核对 UP 主资料…";
   string entry;
   try{entry=await Card(uid);}catch{if(epoch==request)status.Text="资料读取失败，请稍后重试";if(menuTest)Close();return;}
   if(request!=epoch)return;
   if(menuTest){stars.Clear();stars.Add(entry);author=Field(entry,1);Fetch(uid,false);return;}
   if(!fromHome&&MessageBox.Show(this,"将 "+Field(entry,1)+"（"+uid+"）加入我的最爱？","AirBili",MessageBoxButtons.YesNo)!=DialogResult.Yes){Stars();return;}
   if(!Save(new List<string>(stars){entry})){status.Text="保存失败";return;}
   if(fromHome){homeIndex=home.FindIndex(row=>Field(row,3)==uid);homeTop=Math.Max(0,homeIndex-2);ToHome();status.Text="已加入我的最爱  ·  "+Field(entry,1);}
   else{starIndex=stars.Count-1;starTop=Math.Max(0,starIndex-2);Stars();}
   return;
  }
  ResetPage(adding?"lookup":"uploads",adding?"添加 UP 主":author);
  int ticket=epoch;uploads.Clear();offset=0;
  bool fallback=false;
  status.Text="正在读取个人空间…";
  try{
   web.CoreWebView2.Navigate("https://space.bilibili.com/"+uid+"/upload/video");
   for(int i=0;i<28;i++){
    await Task.Delay(450);if(epoch!=ticket)return;
    string raw=(await web.ExecuteScriptAsync(Space.Replace("$UID",uid).Replace("$ADDING",adding?"true":"false"))).Trim('"');
    if(epoch!=ticket)return;
    
    if(raw=="blocked"){
     if(fallback)break;
     fallback=true;status.Text="投稿页暂不可用，正在读取空间首页…";
     web.CoreWebView2.Navigate("https://space.bilibili.com/"+uid+"/");continue;
    }
    if(raw=="null"||raw=="")continue;
    var rows=raw.Split(';');
    
    if(rows.Length<2||i<8&&rows.Length<7)continue;
    int missing=Array.FindAll(rows,r=>r.EndsWith("|")).Length;
    if(menuTest)Trace("missing="+missing);
    if(missing>0&&i<9&&!fallback)continue;
    uploads.AddRange(new ArraySegment<string>(rows,1,rows.Length-1));break;
   }
  }catch(Exception ex){if(ticket!=epoch)return;Trace(ex.GetType().Name);}
  bool cached=uploads.Count==0&&recent.ContainsKey(uid);
  if(cached)uploads.AddRange(recent[uid]);
  else if(uploads.Count>0)recent[uid]=uploads.ToArray();
  Videos();
  if(cached)status.Text="刷新失败，正在显示上次加载的投稿";
  else if(fallback&&uploads.Count>0)status.Text="投稿页暂不可用，显示空间首页视频";
  if(menuTest){
   Trace("uploads="+uploads.Count+" avatar="+(Field(stars[0],2)!="")+" name="+author);
   await Task.Delay(1800);Trace("loaded="+covers.Count);
   if(uploads.Count>6){list.SelectedIndex=6;Browse(3);Trace("offset="+offset);}
   Browse(4);Browse(4);Trace(page+" "+list.SelectedIndex);Browse(2);Browse(3);
  }
 }
 const string Space=@"(()=>{
 if(location.hostname!=='space.bilibili.com'||location.pathname.split('/').filter(x=>/^\d+$/.test(x))[0]!=='$UID')return '';
 const q=s=>document.querySelector(s),enc=encodeURIComponent;
 const src=img=>(img?.getAttribute('data-src')||img?.src||img?.currentSrc||'').replace(/^\/\//,'https://').split('@')[0].split('?')[0];
 if(!location.pathname.includes('/upload/')&&!location.pathname.includes('/video')&&!document.querySelector('a[href*=BV]'))return '';
 if(document.body.innerText.includes('特殊原因无法请求')&&!$ADDING)return 'blocked';
 const out=['profile'],seen=new Set();
 for(const a of document.querySelectorAll('a[href*=BV]')){
  const id=a.href.match(/\/video\/(BV\w{10})/)?.[1];if(!id||seen.has(id))continue;
  const links=[...document.querySelectorAll('a[href*='+id+']')];
  const t=links.find(l=>l.title)?.title||links.find(l=>!l.querySelector('img')&&l.innerText.trim())?.innerText||a.querySelector('img')?.alt;
  if(!t)continue;
  const url=src(q('a[href*='+id+'] img'));
  seen.add(id);out.push(id+'|'+enc(t.trim().slice(0,150))+'|'+enc(url?url+'@640w_360h_1c.jpg':''));
 }
 if(out.length>1)window.scrollBy(0,innerHeight);
 return out.join(';');
 })()";
}
