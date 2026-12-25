using System;
using System.Threading;
class VerifyExit:GuardedForm{
 int exits;
 void Swipe(int code,bool root){Gesture(code,root,c=>{if(c==4&&root)exits++;});}
 void Check(int n){if(exits!=n)throw new Exception("exit count "+exits);}
 [STAThread]static void Main(){
 using(var v=new VerifyExit()){
 v.Swipe(4,false);v.Swipe(4,true);v.Swipe(4,true);v.Check(0);
 Thread.Sleep(450);v.Swipe(4,true);v.Check(1);
 v.Swipe(4,true);Thread.Sleep(2100);v.Swipe(4,true);v.Check(1);
 v.Swipe(2,true);Thread.Sleep(420);v.Swipe(4,true);v.Check(1);
 v.OnDeactivate(EventArgs.Empty);Thread.Sleep(420);v.Swipe(4,true);v.Check(1);
 Console.WriteLine("PASS");
 }}
}
