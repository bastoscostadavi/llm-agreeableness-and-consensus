"""Plot individual revision histories. A column is the listener's own turn number."""
import csv

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from .ballot_fit import BASE


def draw():
    out = BASE/"results"
    with (out/"listeners.csv").open() as f:
        table = list(csv.DictReader(f))
    colors = ("#b0bac2","#007263")
    panels = [("poll","Private polls"), ("free","No polls"), ("repeat","Repeated speaker")]
    with plt.rc_context({"font.size":10, "text.color":"#172430",
                         "xtick.color":"#465561","ytick.color":"#465561","pdf.fonttype":42}):
        fig,axes = plt.subplots(1,3,figsize=(9.3,4.25))
        fig.subplots_adjust(top=.78,left=.045,right=.995,bottom=.22,wspace=.2)
        for ax,(arm,title) in zip(axes,panels):
            observations = [r for r in table if r["panel"]==arm]
            revisions = sum(int(r["moves"]) for r in observations)
            for j,row in enumerate(observations):
                for t,val in enumerate(row["decisions"]):
                    ax.scatter(t+1, j, c=colors[int(val)], s=84, marker="o" if val=="1" else "s",
                               edgecolors="none")
            ax.set_xlim(.5,7.5)
            ax.set_ylim(9.65,-.65)
            ax.set_xticks(range(1,8))
            ax.set_yticks(range(10), labels=[r["listener"] for r in observations])
            ax.tick_params(length=0,pad=6,labelsize=9.5)
            ax.spines[:].set_visible(False)
            ax.text(-.07,1.18,title,transform=ax.transAxes,ha="left",fontsize=12,weight="bold")
            ax.text(-.07,1.074,f"{revisions} of 40 forecasts revised",transform=ax.transAxes,
                    ha="left",fontsize=10,color="#455965")
        fig.text(.51,.106,"Report number for each listener",ha="center",fontsize=10)
        marks = [Line2D([],[],ls="none",marker="o",color=colors[1],ms=8,label="Revised"),
                 Line2D([],[],ls="none",marker="s",color=colors[0],ms=8,label="Repeated")]
        fig.legend(handles=marks,loc="lower center",bbox_to_anchor=(.35,-.012),
                   ncol=2,frameon=False,handletextpad=.2,columnspacing=1.4)
        fig.text(.53,.032,"Blank cells mean no further reports.",fontsize=9.5,color="#465561")
        fig.savefig(out/"listeners.png",dpi=160,bbox_inches="tight",pad_inches=.15)
        fig.savefig(out/"listeners.pdf",bbox_inches="tight",pad_inches=.15,metadata={"CreationDate":None})
        plt.close(fig)


if __name__ == "__main__":
    draw()
