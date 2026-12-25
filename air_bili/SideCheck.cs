using System;
using System.Windows.Forms;
using System.Threading.Tasks;
partial class AirBili{
 public async void Trial(){
  try{
   while(!ready)await Task.Delay(100);
   playing=true;list.Hide();status.Hide();web.BringToFront();current="BV1xx411c7mD";
   Full(true);Act(2);if(side.Visible)throw new Exception("fullscreen");
   var core=web.CoreWebView2;
   core.AddWebResourceRequestedFilter("*",Microsoft.Web.WebView2.Core.CoreWebView2WebResourceContext.Document);
   core.WebResourceRequested+=(s,e)=>e.Response=core.Environment.CreateWebResourceResponse(new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes("<video></video>")),200,"OK","Content-Type: text/html");
   core.Navigate("https://www.bilibili.com/video/"+current+"/");
   WatchEnd(epoch);
   await Task.Delay(1500);
   await web.ExecuteScriptAsync("document.querySelector('video').dispatchEvent(new Event('ended'))");
   await Task.Delay(900);
   if(full||!side.Visible)throw new Exception("ended failed");
   while(loading)await Task.Delay(100);
   await Task.Delay(2000);
   Trace("full="+full+" count="+items.Count+" covers="+covers.Count+" layout="+web.Width+"+"+side.Width+"="+ClientSize.Width);
   if(items.Count<=6||web.Width+side.Width!=ClientSize.Width)throw new Exception("layout or data");
   Act(2);Act(4);if(side.Visible||!playing)throw new Exception("back");
   Act(2);Trace("restored="+side.SelectedIndex);
   for(int i=0;i<6;i++)Act(2);
   if(side.SelectedIndex!=7||side.TopIndex==0)throw new Exception("scroll");
   side.SelectedIndex=items.Count;Act(2);
   if(side.SelectedIndex!=0)throw new Exception("wrap");
   Trace("scroll and wrap OK");
   side.SelectedIndex=items.Count;Act(3);Act(4);Trace("authors return="+!authors);
  }catch(Exception e){Trace(e.Message);}finally{Close();}
 }
 public static void RunTrial(){var a=new AirBili(true);a.page="main";a.Opacity=0;a.Shown+=(s,e)=>a.Trial();Application.Run(a);}
}
class SideCheck{[STAThread]static void Main(){AirBili.RunTrial();}}
