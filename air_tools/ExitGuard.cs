using System;
using System.Diagnostics;
using System.Drawing;
using System.Windows.Forms;

// Keep the original form in the foreground so AirTouch can route the second swipe.
class GuardedForm : Form {
    const int WindowMs=2000, DebounceMs=350;
    readonly Stopwatch elapsed=new Stopwatch();
    readonly Timer expiry=new Timer{Interval=WindowMs};
    Label prompt;
    protected GuardedForm(){
        expiry.Tick+=(s,e)=>CancelExit();
        Deactivate+=(s,e)=>CancelExit();
        ClientSizeChanged+=(s,e)=>CancelExit();
        Disposed+=(s,e)=>expiry.Dispose();
    }
    void CancelExit(){
        if(!elapsed.IsRunning)return;
        elapsed.Reset();expiry.Stop();
        if(prompt!=null&&!prompt.IsDisposed)prompt.Hide();
    }
    protected void Gesture(int code,bool exits,Action<int> act){
        if(code==4&&exits){
            long ms=elapsed.ElapsedMilliseconds;
            if(elapsed.IsRunning&&ms<DebounceMs)return;
            if(!elapsed.IsRunning||ms>=WindowMs){
                CancelExit();
                if(prompt==null){
                    prompt=new Label{Text="2 秒内再左拨一次退出",TextAlign=ContentAlignment.MiddleCenter,
                        BackColor=Color.FromArgb(255,190,67),ForeColor=Color.FromArgb(20,30,45),
                        Font=new Font("Microsoft YaHei UI",19,FontStyle.Bold,GraphicsUnit.Pixel)};
                    prompt.Click+=(s,e)=>CancelExit();
                    Controls.Add(prompt);
                }
                prompt.SetBounds((ClientSize.Width-300)/2,(ClientSize.Height-54)/2,300,54);
                prompt.Show();prompt.BringToFront();
                elapsed.Restart();expiry.Start();
                return;
            }
        }
        CancelExit();act(code);
    }
    protected override void OnKeyDown(KeyEventArgs e){CancelExit();base.OnKeyDown(e);}
    protected override void WndProc(ref Message m){
        if(m.Msg==0x201||m.Msg==0x204||m.Msg==0x210||m.Msg==0x100||m.Msg==0x20A)CancelExit();
        base.WndProc(ref m);
    }
}
