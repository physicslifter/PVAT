"""
GUI for performing analysis

"""

from pathlib import Path
from datetime import datetime
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, TextBox, RadioButtons
from VISAR import VISARImage, RefImage
from AnalysisManager import AnalysisManager
from InteractivePlots import BeamAligner, ShotAligner, ShotRefAligner

BANNER = '=================================\n=================================\n   ______     ___  _____ \n  |  _ \\ \\   / / \\|_   _|\n  | |_) \\ \\ / / _ \\ | |  \n  |  __/ \\ V / ___ \\| |  \n  |_|     \\_/_/   \\_\\_|  \n                         \nPython VISAR Analysis Tool\n'

TYPES = ("BeamRef", "ShotRef", "Shot", "Other")
SOURCE_DIRS = {"Real Data": "Real", "Synthetic Data": "Synthetic"}
REQUIRED = {"BeamRef": ("info.csv", "correction.csv", "lineouts.csv"),
            "ShotRef": ("info.csv", "time.csv"), "Shot": ("info.csv", "time.csv")}


def normalize_path(p):
    return os.path.normcase(os.path.normpath(os.path.abspath(str(p))))


def field(value):
    if pd.isna(value) or str(value).strip().lower() in ("", "nan", "none"):
        return ""
    return str(value).strip().removesuffix(".0")


def matches(meta, filters):
    source = filters.get("source", "All")
    kind = filters.get("type", "All")
    shot = field(filters.get("shot", ""))
    visar = field(filters.get("visar", ""))
    actual_shot = field(meta.get("Shot no.", ""))
    if source != "All" and field(meta.get("DataSource", "")) != source:
        return False
    if kind != "All" and field(meta.get("Type", "")).lower() != kind.lower():
        return False
    if shot.lower() == "other" and actual_shot.lower() not in ("", "other"):
        return False
    if shot and shot.lower() != "other" and shot != actual_shot:
        return False
    return not visar or visar == field(meta.get("Visar", ""))


def find_real_data_files(csv_path, shot_input='', visar_input='', type_input='All'):
    df = pd.read_csv(csv_path, dtype=str)
    df.columns = df.columns.str.strip()
    mask = df.apply(lambda r: matches({"Shot no.": r.get("Shot no."), "Visar": r.get("VISAR"),
                                       "Type": r.get("Type")},
                                      {"shot": shot_input, "visar": visar_input, "type": type_input}), axis=1)
    return df[mask]


class AnalysisGUI:
    def __init__(self):
        config = Path(__file__).resolve().parent / "data_dir.txt"
        if not config.is_file():
            raise FileNotFoundError("Run python setup.py first.")
        self.data_dir = Path(config.read_text().strip()).resolve()
        if not self.data_dir.is_dir():
            raise FileNotFoundError(f"Configured data folder not found: {self.data_dir}")
        self.root = self.data_dir / "Analysis"
        self.root.mkdir(exist_ok=True)
        for sub in SOURCE_DIRS.values():
            (self.root / sub).mkdir(exist_ok=True)
        self.base_analysis_dir = str(self.root)
        self.real_data_csv = str(self.data_dir / "real_info.csv")
        self.synthetic_data_csv = str(self.data_dir / "SyntheticData" / "synthetic_info.csv")
        self.data_source = None
        self.analysis_name = None
        self.analysis_folder = None
        self.analysis_manager = None
        self._meta_cache = {}
        self._open_aligners = []
        self._visible_group = None
        self.search_input = {"source": "All", "shot": "", "visar": ""}
        self.fig, self.ax = plt.subplots(figsize=(10, 7.5))
        self.widgets = []
        self.show_main_prompt()
        plt.show()

    def clear_widgets(self):
        self._visible_group = None
        for widget in self.widgets:
            widget.disconnect_events()
            widget.ax.remove()
        self.widgets = []
        self.ax.clear()
        self.ax.axis("off")

    def _screen(self, title, message=""):
        self.clear_widgets()
        self.ax.set_position([0.04, 0.05, 0.92, 0.9])
        self.ax.text(.5,.98,title,ha="center",va="top",fontsize=15,fontweight="bold")
        self._message = self.ax.text(.5,.91,message,ha="center",va="top",fontsize=10,wrap=True)

    def _say(self, message):
        self._message.set_text(message)
        print(message)
        self.fig.canvas.draw_idle()

    def _nav_button(self, bounds, label, callback, color="0.85"):
        btn = Button(self.fig.add_axes(bounds), label, color=color)
        btn.label.set_fontsize(10)
        btn.on_clicked(callback)
        self.widgets.append(btn)
        return btn

    def _radio(self, bounds, choices, value):
        radio = RadioButtons(self.fig.add_axes(bounds), choices, active=choices.index(value))
        for label in radio.labels:
            label.set_fontsize(10)
        self.widgets.append(radio)
        return radio

    def _textbox(self, bounds, label, initial=""):
        box = TextBox(self.fig.add_axes(bounds), label, initial=initial)
        box.label.set_fontsize(10)
        self.widgets.append(box)
        return box

    def show_main_prompt(self):
        self.clear_widgets()
        self.ax.set_position([.04,.05,.92,.9])
        self.ax.text(.5,.98, BANNER, fontsize=14, fontfamily='monospace', ha='center', va='top')
        self.ax.text(.5,.25,"What would you like to do?",fontsize=16,fontweight='bold',ha='center',va='top')
        self._nav_button([.20,.10,.25,.10],"Start New Analysis",lambda e:self.prompt_data_source(True))
        self._nav_button([.55,.10,.25,.10],"Open Saved Analysis",lambda e:self.prompt_open_saved())
        self.fig.canvas.draw_idle()

    def prompt_data_source(self, new=True):
        self._screen("Select data source", "Choose once for this analysis group.")
        for i, source in enumerate(SOURCE_DIRS):
            self._nav_button([.20+i*.33,.43,.27,.10],source,lambda e,s=source:self.prompt_analysis_name(True,s))
        self._nav_button([.38,.08,.24,.06],"Back",lambda e:self.show_main_prompt())
        self.fig.canvas.draw_idle()

    def prompt_analysis_name(self,new,data_source):
        self._screen("Analysis group name",data_source+" — new or existing group")
        text = self._textbox([.30,.46,.52,.08],"Name ")
        def submit(_=None):
            name = text.text.strip()
            if not name or name in ('.','..') or any(c in name for c in '/\\:*?"<>|'):
                self._say("Enter a valid group name.")
                return
            self.show_group(self.root / SOURCE_DIRS[data_source] / name)
        text.on_submit(submit)
        self._nav_button([.38,.30,.24,.07],"Open / Create",submit)
        self._nav_button([.38,.08,.24,.06],"Back",lambda e:self.prompt_data_source(True))
        self.fig.canvas.draw_idle()

    def _meta(self, folder):
        path = Path(folder) / "info.xlsx"
        stamp = path.stat().st_mtime_ns
        if path not in self._meta_cache or self._meta_cache[path][0] != stamp:
            table = pd.read_excel(path, dtype=str)
            if table.empty:
                raise ValueError("empty instance metadata")
            meta = table.iloc[0].fillna("").to_dict()
            self._meta_cache[path] = (stamp, meta)
        return self._meta_cache[path][1].copy()

    def _entries(self, group):
        result=[]
        for kind in TYPES:
            for meta_path in (Path(group)/kind).glob("*/*/info.xlsx"):
                folder=meta_path.parent
                try:
                    meta=self._meta(folder)
                    meta["Type"]=kind
                    if not field(meta.get("DataSource")):
                        meta["DataSource"] = self._path_source(group) or ""
                    required=REQUIRED.get(kind,())
                    ready=bool(required) and all((folder/f).is_file() for f in required)
                    files=[p for p in folder.iterdir() if p.is_file() and p.name in
                           ("info.xlsx","info.csv","time.csv","lineouts.csv","correction.csv","progress.csv","phase.csv","velocity.csv","analysis_params.csv","analysis_state.npz")
                           and not (kind=="BeamRef" and p.name=="info.csv")]
                    # File mtime is the last recorded write, not a claim of scientific completion.
                    stamp=max(p.stat().st_mtime for p in files)
                    version=folder.name.rsplit('_',1)[-1]
                    result.append(dict(kind=kind,base=folder.parent.name,folder=folder,meta=meta,ready=ready,stamp=stamp,number=int(version) if version.isdigit() else -1))
                except (OSError,ValueError,IndexError) as exc:
                    print(f"Cannot read {meta_path}: {exc}")
        return sorted(result,key=lambda r:(r['stamp'],str(r['folder'])),reverse=True)

    def _path_source(self,group):
        parent=Path(group).parent
        for source,dirname in SOURCE_DIRS.items():
            if parent == self.root / dirname:
                return source
        return None

    def _group_source(self, group, entries=None):
        return self._path_source(group)

    def _groups(self):
        return sorted((p for dirname in SOURCE_DIRS.values()
                       for p in (self.root/dirname).iterdir() if p.is_dir()),
                      key=lambda p:(p.name.casefold(),str(p)))

    def _filtered_groups(self, filters):
        result=[]
        narrow=bool(filters.get('shot') or filters.get('visar'))
        for group in self._groups():
            source=self._path_source(group)
            if filters['source'] not in ('All',source):continue
            if not narrow or any(matches(e['meta'],filters) for e in self._entries(group)):
                result.append((group,source))
        return result

    def prompt_open_saved(self,page=0):
        self._screen("Search your analysis", "Select a folder on the left, or narrow the list with optional filters.")
        f=self.search_input.copy()
        groups=self._filtered_groups(f)
        size=7
        page=max(0,min(page,max(0,(len(groups)-1)//size)))
        self.ax.text(.20,.835,"Analysis folders",ha="center",fontsize=12,fontweight="bold")
        self.ax.text(.72,.835,"Search filters",ha="center",fontsize=12,fontweight="bold")
        source=self._radio([.56,.63,.37,.14],["All","Real Data","Synthetic Data"],f['source'])
        shot=self._textbox([.71,.49,.22,.06],"Shot ",f['shot'])
        visar=self._textbox([.71,.38,.22,.06],"VISAR ",f['visar'])
        def current():
            return dict(source=source.value_selected,shot=shot.text.strip(),visar=visar.text.strip())
        def search(e):
            self.search_input=current()
            self.prompt_open_saved()
        def step(p):
            # Preserve applied filters; unsent edits are intentionally applied only by Search.
            self.prompt_open_saved(p)
        for i,(group,src) in enumerate(groups[page*size:(page+1)*size]):
            tag=SOURCE_DIRS[src]
            self._nav_button([.06,.68-i*.075,.40,.06],f"{group.name}  [{tag}]",lambda e,g=group:self.show_group(g))
        self._nav_button([.06,.746,.40,.039],"Up",lambda e:step(page-1))
        self._nav_button([.06,.175,.40,.045],"Down",lambda e:step(page+1))
        self.ax.text(.24,.105,f"{len(groups)} folders · Page {page+1}/{max(1,(len(groups)+size-1)//size)}",ha="center",fontsize=9)
        self._nav_button([.56,.13,.37,.06],"Search Existing Analysis",search)
        def reset(e):
            self.search_input=dict(source='All',shot='',visar='')
            self.prompt_open_saved()
        self._nav_button([.56,.05,.17,.05],"Clear Filters",reset)
        self._nav_button([.76,.05,.17,.05],"Main Menu",lambda e:self.show_main_prompt())
        if not groups:self.ax.text(.23,.47,"No matching folders",ha="center")
        self.fig.canvas.draw_idle()

    def _activate(self,group,entries=None):
        group=Path(group).resolve()
        self.analysis_name=group.name
        self.analysis_folder=str(group)
        self.data_source=self._group_source(group,entries)
        self.analysis_manager=AnalysisManager(str(group.parent))
        self.analysis_manager.create_or_open_analysis(group.name)

    def _latest(self, entries, kind):
        candidates=[e for e in entries if e['kind']==kind]
        if not candidates:return None
        # In new groups each type has one image: use numeric version order.
        if len({e['base'] for e in candidates})==1:
            return max(candidates,key=lambda e:(e['number'],e['stamp']))
        return max(candidates,key=lambda e:(e['stamp'],e['number']))

    def _ordered_entries(self,entries):
        latest=[]
        for kind in TYPES:
            item=self._latest(entries,kind)
            if item:latest.append(item)
        return latest+[e for e in entries if e not in latest],{e['folder'] for e in latest}

    def show_group(self,group,page=0,message=None):
        group=Path(group).resolve()
        entries=self._entries(group)
        self._activate(group,entries)
        ordered,latest=self._ordered_entries(entries)
        self._screen(f"{group.name}  |  {self.data_source}",message or self._group_message(entries))
        self._visible_group=group
        size=6
        page=max(0,min(page,max(0,(len(ordered)-1)//size)))
        for i,entry in enumerate(ordered[page*size:(page+1)*size]):
            y=.77-i*.087
            stamp=datetime.fromtimestamp(entry['stamp']).strftime('%Y-%m-%d %H:%M')
            status='Files saved' if entry['ready'] else 'Draft' if entry['kind']!='Other' else 'Image'
            lead='Latest · ' if entry['folder'] in latest else ''
            if entry['kind']=='Shot' and entry['ready'] and (entry['folder']/'analysis_params.csv').is_file() and (entry['folder']/'velocity.csv').is_file():
                status='Analysis saved'
            if entry['kind']=='Shot' and entry['ready'] and (entry['folder']/'analysis_state.npz').is_file():
                status='Analysis progress saved'
            sweep=field(entry['meta'].get('sweep_speed'))
            status += f' · {sweep} ns' if sweep else ''
            label=f"{lead}{entry['kind']} | {entry['folder'].name}\n{status} · {stamp}"
            if entry['kind']=='Shot' and entry['ready']:
                self._nav_button([.06,y,.51,.074],label,lambda e,r=entry:self._open_entry(group,r))
                self._nav_button([.59,y,.14,.074],"Analysis",lambda e,r=entry:self.launch_analysis_plot_from_shot(str(r['folder'])))
            else:
                self._nav_button([.06,y,.67,.074],label,lambda e,r=entry:self._open_entry(group,r))
            self._nav_button([.75,y,.19,.074],"New Version",lambda e,r=entry:self._new_version(group,r))
        if not ordered:self.ax.text(.5,.60,"No analyses yet. Add an image below.",ha="center")
        self._nav_button([.06,.235,.16,.042],"Up",lambda e:self.show_group(group,page-1))
        self._nav_button([.78,.235,.16,.042],"Down",lambda e:self.show_group(group,page+1))
        self.ax.text(.5,.225,f"Page {page+1}/{max(1,(len(ordered)+size-1)//size)} · {len(ordered)} versions",ha="center",fontsize=9)
        if self.data_source:
            for i,kind in enumerate(TYPES):
                existing=self._latest(entries,kind)
                label=('Open ' if existing else 'Add ')+kind
                self._nav_button([.06+i*.225,.13,.205,.065],label,
                    lambda e,k=kind,r=existing:self._open_entry(group,r) if r else self._pick_image(group,k))
        self._nav_button([.06,.04,.26,.055],"Back to Search",lambda e:self.prompt_open_saved())
        self._nav_button([.37,.04,.26,.055],"Refresh",lambda e:self.show_group(group))
        self._nav_button([.68,.04,.26,.055],"Main Menu",lambda e:self.show_main_prompt())
        self.fig.canvas.draw_idle()

    def _csv(self):
        return self.synthetic_data_csv if self.data_source=='Synthetic Data' else self.real_data_csv

    def _pick_image(self,group,kind,filters=None,page=0):
        self._activate(group)
        entries=self._entries(group)
        counterpart=self._latest(entries,'Shot' if kind=='ShotRef' else 'ShotRef') if kind in ('Shot','ShotRef') else None
        anchor=counterpart or next((self._latest(entries,k) for k in ('Shot','ShotRef','BeamRef') if self._latest(entries,k)),None)
        if filters is None:
            filters={'shot':field(counterpart['meta'].get('Shot no.')) if counterpart else '',
                     'visar':field(anchor['meta'].get('Visar')) if anchor else ''}
        try:
            df=pd.read_csv(self._csv(),dtype=str)
            df.columns=df.columns.str.strip().str.lower()
            rows=[]
            for _,r in df.iterrows():
                path=field(r.get('filepath',''))
                if not path or not os.path.isfile(path):continue
                if matches({'Type':r.get('type',''),'Shot no.':r.get('shot no.',''),'Visar':r.get('visar','')},dict(filters,type=kind)):
                    if anchor and self.data_source=='Real Data':
                        a=field(anchor['meta'].get('Visar')); b=field(r.get('visar'))
                        if a and b and a!=b:continue
                        if counterpart and not self._same_shot(counterpart['meta'],{'Shot no.':r.get('shot no.')}):continue
                        # Do not hide different sweeps merely because a BeamRef
                        # was opened first with an assumed sweep. A Shot and its
                        # corresponding ShotRef must still match one another.
                        sweep=field(r.get('sweep_time',r.get('sweep_speed','')))
                        if counterpart and sweep:
                            try:
                                if not np.isclose(float(sweep),float(counterpart['meta']['sweep_speed'])):continue
                            except (ValueError,TypeError,KeyError):pass
                    rows.append((path,r))
            if self.data_source=='Synthetic Data' and len(rows)==1:
                self._create_image(group,kind,rows[0][0]);return
        except Exception as exc:
            self.show_group(group,message=f"Cannot read image metadata: {exc}");return
        self._screen(f"Select {kind}",f"{group.name} · {self.data_source} · {len(rows)} matching images")
        shot=self._textbox([.24,.77,.22,.055],"Shot ",filters['shot'])
        visar=self._textbox([.61,.77,.16,.055],"VISAR ",filters['visar'])
        def search(e):self._pick_image(group,kind,dict(shot=shot.text.strip(),visar=visar.text.strip()))
        self._nav_button([.79,.77,.15,.055],"Search",search)
        size=7;page=max(0,min(page,max(0,(len(rows)-1)//size)))
        for i,(path,row) in enumerate(rows[page*size:(page+1)*size]):
            sweep=field(row.get('sweep_time',row.get('sweep_speed','')))
            label=os.path.basename(path)
            if self.data_source=='Real Data':label+=f'  |  {sweep} ns' if sweep else '  |  sweep not recorded'
            self._nav_button([.07,.68-i*.075,.86,.06],label,lambda e,p=path:self._create_image(group,kind,p))
        if not rows:self.ax.text(.5,.45,"No matching files. Check filters and the corresponding Shot / ShotRef settings.",ha="center")
        self._nav_button([.07,.12,.20,.055],"Up",lambda e:self._pick_image(group,kind,filters,page-1))
        self._nav_button([.73,.12,.20,.055],"Down",lambda e:self._pick_image(group,kind,filters,page+1))
        self.ax.text(.5,.10,f"Page {page+1}/{max(1,(len(rows)+size-1)//size)}",ha="center")
        self._nav_button([.37,.04,.26,.055],"Back to Group",lambda e:self.show_group(group))
        self.fig.canvas.draw_idle()

    def _compatible(self, candidate, meta):
        if candidate.get('DataSource') != meta.get('DataSource'):return False
        a,b=field(candidate.get('Visar')),field(meta.get('Visar'))
        if a and b and a!=b:return False
        try:
            if not np.isclose(float(candidate['sweep_speed']),float(meta['sweep_speed'])):return False
        except (KeyError,ValueError,TypeError):return False
        return True

    def _same_shot(self, a, b):
        # Default to same numbered shot for a corresponding ShotRef; do not infer
        # that two different numbered shots share a valid reference.
        x,y=field(a.get('Shot no.')),field(b.get('Shot no.'))
        return not (x and y and x!=y)

    def _link_status(self, group, kind, meta):
        if kind not in ('Shot','ShotRef'):return ''
        entries=self._entries(group)
        beams=[e for e in entries if e['kind']=='BeamRef']
        if not beams:return 'Add BeamRef to this group, calibrate and save it.'
        compatible=[e for e in beams if self._compatible(e['meta'],meta)]
        if not compatible:
            b=beams[0]['meta']
            return (f"BeamRef mismatch: VISAR {field(b.get('Visar')) or '?'} / {b.get('sweep_speed','?')} ns; "
                    f"image VISAR {field(meta.get('Visar')) or '?'} / {meta.get('sweep_speed','?')} ns.\n"
                    "Use New Version on BeamRef to verify its sweep, or choose a matching reference in a new group.")
        if not any(e['ready'] for e in compatible):return 'BeamRef incomplete: apply correction and save lineouts first.'
        if not field(meta.get('beam_ref_path')):return 'No usable BeamRef assigned. Reopen the draft after saving a compatible reference.'
        if kind=='Shot' and not field(meta.get('shot_ref_path')):
            refs=[e for e in entries if e['kind']=='ShotRef']
            if not refs:return 'Add and save the corresponding ShotRef before calibrating Shot.'
            if not any(self._same_shot(e['meta'],meta) and self._compatible(e['meta'],meta) for e in refs):
                return 'ShotRef mismatch: use the same shot number, VISAR and sweep setting.'
            return 'Save a compatible ShotRef using the same BeamRef, then reopen Shot.'
        return 'References assigned. Apply corrections, then save calibration.'

    def _group_message(self, entries):
        for kind in ('Shot','ShotRef'):
            item=self._latest(entries,kind)
            if item and not item['ready']:
                proposed=self._choose_links(item['folder'].parents[2],kind,dict(item['meta'],beam_ref_path='',shot_ref_path=''))
                return self._link_status(item['folder'].parents[2],kind,proposed)
        return 'Open a version or add an image. Latest versions appear first.'

    def _choose_links(self,group,kind,meta):
        """Choose newest compatible saved refs in this group; never across groups."""
        entries=self._entries(group)
        if kind not in ('ShotRef','Shot'):return meta
        beams=[e for e in entries if e['kind']=='BeamRef' and e['ready'] and self._compatible(e['meta'],meta)]
        pinned=field(meta.get('beam_ref_path'))
        if pinned:
            beams=[e for e in beams if normalize_path(e['folder'])==normalize_path(pinned)]
        # Do not guess between different reference TIFFs in older multi-image groups.
        if len({normalize_path(e['meta'].get('Filepath','')) for e in beams})>1:
            return meta
        beams.sort(key=lambda e:(e['number'],e['stamp']),reverse=True)
        beam_by_path={normalize_path(e['folder']):e for e in beams}
        if kind=='Shot':
            refs=[e for e in entries if e['kind']=='ShotRef' and e['ready'] and self._compatible(e['meta'],meta) and self._same_shot(e['meta'],meta)]
            if len({normalize_path(e['meta'].get('Filepath','')) for e in refs})>1:
                refs=[]
            for ref in sorted(refs,key=lambda e:(e['number'],e['stamp']),reverse=True):
                try:
                    cal=pd.read_csv(ref['folder']/'info.csv').iloc[0]
                    beam=beam_by_path.get(normalize_path(cal.get('beam_ref','')))
                    if beam is not None and np.isfinite(float(cal['shear'])):
                        meta['beam_ref_path']=str(beam['folder'])
                        meta['shot_ref_path']=str(ref['folder'])
                        return meta
                except (OSError,ValueError,KeyError,IndexError,TypeError):continue
        if beams:meta['beam_ref_path']=str(beams[0]['folder'])
        return meta

    def _recorded_sweep(self, path):
        table=pd.read_csv(self._csv(),dtype=str)
        table.columns=table.columns.str.strip().str.lower()
        rows=table[table['filepath'].fillna('').apply(normalize_path)==normalize_path(path)]
        value=field(rows.iloc[0].get('sweep_time',rows.iloc[0].get('sweep_speed',''))) if not rows.empty else ''
        try:
            value=float(value)
            return value if np.isfinite(value) and value>0 else None
        except (ValueError,TypeError):return None

    def _beam_sweep_screen(self,group,path,suggested,callback):
        self._screen('BeamRef sweep setting','The shot log has no sweep for this timing reference. Verify its acquisition setting.')
        self.ax.text(.5,.72,os.path.basename(path),ha='center',fontsize=11)
        self.ax.text(.5,.62,'The proposed value is from the group, or the original 20 ns default.',ha='center',fontsize=10,wrap=True)
        entry=self._textbox([.35,.45,.30,.07],'Sweep (ns) ',str(suggested))
        def confirm(event):
            try:
                value=float(entry.text)
                if not np.isfinite(value) or value<=0:raise ValueError()
            except ValueError:
                self._say('Enter a positive numeric sweep in ns.');return
            callback(value)
        self._nav_button([.31,.30,.38,.07],'Use this setting / Calibrate',confirm)
        self._nav_button([.38,.10,.24,.06],'Back to Group',lambda e:self.show_group(group))
        self.fig.canvas.draw_idle()

    def _create_image(self,group,kind,path,beam_sweep=None):
        self._activate(group)
        try:
            if any(e['kind']==kind for e in self._entries(group)):
                self.show_group(group,message=f"{kind} already exists. Open it or use New Version.");return
            meta=self.analysis_manager.extract_info_from_csv(path,self._csv())
            meta['DataSource']=self.data_source;meta['Type']=kind
            if self.data_source=='Real Data' and kind!='Other':
                recorded=self._recorded_sweep(path)
                entries=self._entries(group)
                counterpart=self._latest(entries,'Shot' if kind=='ShotRef' else 'ShotRef') if kind in ('Shot','ShotRef') else None
                shot_anchor=self._latest(entries,'Shot') or self._latest(entries,'ShotRef')
                anchor=counterpart or shot_anchor or self._latest(entries,'BeamRef')
                if kind=='BeamRef' and recorded is None and beam_sweep is None:
                    proposed=float(shot_anchor['meta']['sweep_speed']) if shot_anchor else 20.0
                    self._beam_sweep_screen(group,path,proposed,lambda value:self._create_image(group,kind,path,value));return
                if recorded is None:
                    meta['sweep_speed']=float(beam_sweep) if beam_sweep is not None else 20.0
                    meta['Notes']=('Sweep time missing in shot log; user-selected BeamRef setting; verify acquisition setting.' if beam_sweep is not None else 'Sweep time missing in shot log; original 20 ns default assumed. Verify acquisition setting.')
                else:meta['sweep_speed']=recorded
                # Channel is fixed within the group. Do not block a Shot draft
                # due solely to a mismatched BeamRef sweep.
                if anchor and field(anchor['meta'].get('Visar')) and field(meta.get('Visar')) and field(anchor['meta'].get('Visar'))!=field(meta.get('Visar')):
                    self.show_group(group,message='Selected image has a different VISAR channel.');return
                if counterpart and (not self._same_shot(counterpart['meta'],meta) or not self._compatible(counterpart['meta'],meta)):
                    self.show_group(group,message='Select the corresponding Shot / ShotRef number and sweep setting.');return
                if kind=='BeamRef' and shot_anchor and not self._compatible(shot_anchor['meta'],meta):
                    self.show_group(group,message='BeamRef sweep differs from the Shot / ShotRef. Verify the reference acquisition setting.');return
            meta=self._choose_links(group,kind,meta)
            folder=self.analysis_manager.save_analysis_instance(kind,meta['Name'],meta,notes=meta.get('Notes',''),allow_missing_refs=True)
            self._open_entry(group,dict(kind=kind,folder=Path(folder),meta=meta,base=meta['Name'],ready=False))
        except Exception as exc:self.show_group(group,message=f"Cannot create {kind}: {exc}")

    def _new_version(self,group,entry,beam_sweep=None):
        self._activate(group)
        try:
            meta=entry['meta'].copy()
            if entry['kind']=='BeamRef' and self.data_source=='Real Data':
                recorded=self._recorded_sweep(meta['Filepath'])
                entries=self._entries(group)
                target=self._latest(entries,'Shot') or self._latest(entries,'ShotRef')
                if recorded is None and beam_sweep is None:
                    proposed=float(target['meta']['sweep_speed']) if target else float(meta['sweep_speed'])
                    self._beam_sweep_screen(group,meta['Filepath'],proposed,lambda value:self._new_version(group,entry,value));return
                if beam_sweep is not None:
                    meta['sweep_speed']=float(beam_sweep)
                    meta['Notes']='Sweep time missing in shot log; user-selected BeamRef setting; verify acquisition setting.'
                if target and not self._compatible(target['meta'],meta):
                    self.show_group(group,message='BeamRef sweep does not match Shot / ShotRef. Verify acquisition settings.');return
            meta['beam_ref_path']='';meta['shot_ref_path']='' 
            meta=self._choose_links(group,entry['kind'],meta)
            folder=self.analysis_manager.save_analysis_instance(entry['kind'],entry['base'],meta,notes=(meta.get('Notes','')+' | New calibration version').strip(' |'),allow_missing_refs=True)
            self._open_entry(group,dict(entry,folder=Path(folder),meta=meta,ready=False))
        except Exception as exc:self.show_group(group,message=f"Cannot create version: {exc}")

    def _open_entry(self,group,entry):
        group=Path(group)
        self._activate(group)
        folder=Path(entry['folder']);kind=entry['kind']
        try:
            meta=self._meta(folder)
            # Only unsaved drafts can acquire or refresh reference associations.
            # A partial beam-only association must not block a newly saved matching pair.
            if kind in ('Shot','ShotRef') and not entry['ready']:
                proposed=dict(meta,beam_ref_path='',shot_ref_path='')
                proposed=self._choose_links(group,kind,proposed)
                if proposed != meta:
                    meta=proposed
                    pd.DataFrame([meta]).to_excel(folder/'info.xlsx',index=False)
                    for index in (group/'info.xlsx', group.parent/'info.xlsx'):
                        if not index.is_file():continue
                        table=pd.read_excel(index,dtype=str).fillna('')
                        if 'Analysis_Path' not in table:continue
                        mask=table['Analysis_Path'].apply(normalize_path)==normalize_path(folder)
                        for col in ('beam_ref_path','shot_ref_path'):
                            if col not in table:table[col]=''
                            table.loc[mask,col]=meta.get(col,'')
                        table.to_excel(index,index=False)
            message=self._link_status(group,kind,meta) if not entry['ready'] else ''
            if "original 20 ns default assumed" in field(meta.get('Notes','')):
                message=(message+" " if message else "")+"Sweep assumed: 20 ns (verify acquisition setting)."
            self.show_group(group,message=message or None)
            self.launch_interactive_plot(str(folder),kind)
        except Exception as exc:self.show_group(group,message=f"Cannot open version: {exc}")

    def launch_interactive_plot(self, instance_folder, analysis_type, beamref_file=None):
        """
        Launch the correct interactive plot for the analysis_type.
        """
        
        info_path = os.path.join(instance_folder, "info.xlsx")
        if not os.path.exists(info_path):
            self.ax.set_title("info.xlsx not found in analysis instance.")
            self.fig.canvas.draw_idle()
            return
    
        info = pd.read_excel(info_path).iloc[0].fillna('')
    
        fname = info.get("Filepath", "")
        sweep_speed = info.get("sweep_speed", "")
        slit_size = info.get("slit_size", "")
        
        print(f"Trying to open file: {fname} (type: {type(fname)})")
        if not fname or not isinstance(fname, str) or not os.path.exists(fname):
            raise FileNotFoundError(f"Filepath '{fname}' does not exist or is invalid.")
    
        try:
            sweep_speed = float(sweep_speed)
        except Exception:
            sweep_speed = None
        try:
            slit_size = float(slit_size)
        except Exception:
            slit_size = None
    
        if analysis_type.lower() == "beamref":
            img = RefImage(fname=fname, folder=instance_folder, sweep_speed=sweep_speed, slit_size=slit_size)
            aligner = BeamAligner(img)
            aligner.set_lineout_save_name(os.path.join(instance_folder, "lineouts.csv"))
            aligner.set_correction_save_name(os.path.join(instance_folder, "correction.csv"))
            self._show_group_aligner(aligner)
        elif analysis_type.lower() in ("shot", "shotref"):
            img = VISARImage(fname=fname, sweep_speed=sweep_speed, slit_size=slit_size)
            aligner_cls = ShotAligner if analysis_type.lower() == "shot" else ShotRefAligner
            aligner_kwargs = {}
            if analysis_type.lower() == "shot":
                aligner_kwargs["go_to_analysis_callback"] = self.launch_analysis_plot_from_shot
            aligner = aligner_cls(img, **aligner_kwargs)
            aligner.set_folder(instance_folder)
        
            beamref_path = beamref_file
            if beamref_path is None:
                beamref_path = info.get("beam_ref_path", None)
            saved_info = Path(instance_folder) / "info.csv"
            if saved_info.is_file():
                # The calibration CSV records the references actually applied, not merely selected.
                saved = pd.read_csv(saved_info).iloc[0]
                if field(saved.get("beam_ref", "")):
                    beamref_path = saved["beam_ref"]
            if isinstance(beamref_path, str) and os.path.isdir(beamref_path):
                aligner.set_beam_ref_folder(beamref_path)
            if analysis_type.lower() == "shot":
                shot_ref = info.get("shot_ref_path", "")
                if saved_info.is_file() and field(saved.get("shot_ref", "")):
                    shot_ref = saved["shot_ref"]
                if isinstance(shot_ref, str) and os.path.isdir(shot_ref):
                    aligner.set_shot_ref_folder(shot_ref)
            aligner.reference_status=self._link_status(Path(instance_folder).parents[2],analysis_type,info.to_dict())
            self._show_group_aligner(aligner)
        elif analysis_type.lower() == "other":
            import tifffile
            fig, ax = plt.subplots()
            ax.imshow(tifffile.imread(fname), cmap="gray")
            ax.set_title(os.path.basename(fname))
            fig.show()
        else:
            raise ValueError(f"Unknown analysis type: {analysis_type}")
    
    def _show_group_aligner(self, aligner, group=None):
        self.active_aligner=aligner
        self._open_aligners.append(aligner)
        was=plt.isinteractive()
        plt.ion()
        try:aligner.show_plot()
        finally:
            if not was:plt.ioff()
        group=Path(group or self.analysis_folder)
        def closed(event):
            if aligner in self._open_aligners:self._open_aligners.remove(aligner)
            if self._visible_group==group and plt.fignum_exists(self.fig.number):self.show_group(group)
        aligner.fig.canvas.mpl_connect('close_event',closed)
        def return_to_group():
            plt.close(aligner.fig)
            if aligner in self._open_aligners:self._open_aligners.remove(aligner)
            if plt.fignum_exists(self.fig.number):self.show_group(group)
        aligner.return_to_group=return_to_group

    def launch_analysis_plot_from_shot(self,shot_folder):
        from InteractivePlots import AnalysisPlot
        try:
            self.active_analysis_plot=AnalysisPlot(shot_folder)
            self._show_group_aligner(self.active_analysis_plot, Path(shot_folder).parents[2])
        except Exception as exc: print(f"Cannot open analysis: {exc}")

if __name__=='__main__':
    AnalysisGUI()
