"""Run to compose all panels from their current source code."""

from export_panel import export
import matplotlib.pyplot as plt
import Figure1A as A
import Figure1B as B
import Figure1C as C
import Figure1_key as key

if __name__ == '__main__':
    fig=plt.figure(figsize=(10,9.4))
    def axes(left,bottom,width,height):
        return fig.add_axes([left/10,bottom/9.4,width/10,height/9.4])
    def panel(x,rect):
        l,b,w,h=rect
        return axes(x+l*5,1.8+b*4.5,w*5,h*4.5)
    A.draw(axes(0,6.3,10,3.1))
    B.draw(panel(0,B.PLOT))
    C.draw(panel(5,C.PLOT),panel(5,C.COLORBAR))
    key.draw(axes(0,0,10,1.8))
    export(fig, __file__)
