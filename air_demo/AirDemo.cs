using System;
using System.Drawing;
using System.Windows.Forms;
using System.Runtime.InteropServices;
using System.Drawing.Drawing2D;

class AirDemo : GuardedForm {
    [DllImport("user32.dll")] static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll",CharSet=CharSet.Unicode)] static extern int RegisterWindowMessage(string name);
    static readonly int Signal=RegisterWindowMessage("AirTouch.AirDemo.v1");
    string[] names={"晨曦","浅海","星夜"};
    string[] en={"SUNRISE","LAGOON","MIDNIGHT"};
    Color[] tones={Color.FromArgb(255,161,53),Color.FromArgb(47,193,189),Color.FromArgb(145,129,247)};
    int index=0;
    bool scene=false;
    public AirDemo(){
        Text="AirDemo | AirTouch Lab";
        ClientSize=new Size(660,426);
        StartPosition=FormStartPosition.CenterScreen;
        FormBorderStyle=FormBorderStyle.FixedSingle;
        MaximizeBox=false;
        DoubleBuffered=true;
    }
    void Act(int action){
        if(action==4){if(scene)scene=false;else Close();}
        else if(action==3)scene=true;
        else if(action==1||action==2)index=(index+(action==1?2:1))%3;
        Invalidate();
    }
    protected override void WndProc(ref Message m){
        if(m.Msg==Signal && Signal!=0){
            if(GetForegroundWindow()==Handle && WindowState!=FormWindowState.Minimized)Gesture((int)m.WParam,!scene,Act);
            return;
        }
        base.WndProc(ref m);
    }
    protected override void OnKeyDown(KeyEventArgs e){
        if(e.KeyCode==Keys.Up)Act(1);
        if(e.KeyCode==Keys.Down)Act(2);
        if(e.KeyCode==Keys.Enter)Act(3);
        if(e.KeyCode==Keys.Escape)Act(4);
    }
    protected override void OnMouseClick(MouseEventArgs e){
        if(scene||e.Button==MouseButtons.Right){Act(4);return;}
        if(e.Y>=104 && e.Y<338){index=(e.Y-104)/78;Act(3);}
    }
    static void LabelAt(Graphics g,string text,int x,int y,float size,Color color){
        using(var f=new Font("Microsoft YaHei UI",size,FontStyle.Regular,GraphicsUnit.Pixel))
        using(var b=new SolidBrush(color))g.DrawString(text,f,b,x,y);
    }
    protected override void OnPaint(PaintEventArgs e){
        Graphics g=e.Graphics;
        g.SmoothingMode=SmoothingMode.AntiAlias;
        Color ink=Color.FromArgb(36,54,75),accent=tones[index];
        g.Clear(Color.FromArgb(243,246,250));
        if(scene){
            using(var sky=new LinearGradientBrush(ClientRectangle,ink,accent,90f))g.FillRectangle(sky,ClientRectangle);
            g.FillEllipse(Brushes.White,285,94,90,90);
            for(int j=0;j<6;j++)
                using(var b=new SolidBrush(Color.FromArgb(50,ink)))g.FillEllipse(b,-150+j*21,205+j*21,930,345);
            LabelAt(g,names[index]+"   /   "+en[index],32,26,22,Color.White);
            LabelAt(g,"下挥循环切换场景       左拨返回",32,370,16,Color.White);
            return;
        }
        LabelAt(g,"AirDemo",30,22,30,ink);
        LabelAt(g,"选择场景",32,65,16,ink);
        LabelAt(g,"0"+(index+1)+"   /   03",530,37,16,ink);
        for(int i=0;i<3;i++){
            int y=104+78*i;
            g.FillRectangle(Brushes.White,34,y,592,65);
            using(var b=new SolidBrush(tones[i])){
                g.FillEllipse(b,54,y+20,24,24);
                if(index==i)g.FillRectangle(b,34,y,6,65);
            }
            LabelAt(g,names[i],96,y+17,21,ink);
            LabelAt(g,en[i],187,y+23,14,ink);
            if(i==index)LabelAt(g,"捏合进入   ›",502,y+19,17,ink);
        }
        LabelAt(g,"下挥循环选择      捏合确认      左拨退出",31,368,16,ink);
    }
    [STAThread] static void Main(){
        Application.EnableVisualStyles();
        Application.Run(new AirDemo());
    }
}

