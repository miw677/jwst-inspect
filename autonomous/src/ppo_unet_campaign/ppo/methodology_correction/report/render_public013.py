"""Plain-language four-page PDF, only from actual root-accepted study inputs.

Source preparation may precede results. No placeholder data, scoring, model
loads, browser or archive creation. Root's PDF-operation marker already ran;
this source does not repeat it. Render and inspect all actual PDF pages later.
"""
from pathlib import Path
import argparse,json,hashlib,sys,html
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'full-study012'))
from contracts import validate,sha
from build import refs

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--root-acceptance',type=Path,required=True);p.add_argument('--root-acceptance-sha256',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    assert sha(a.root_acceptance)==a.root_acceptance_sha256
    data=json.loads(a.inputs.read_bytes());receipt=json.loads(a.root_acceptance.read_bytes());validate(data,receipt,a.inputs)
    assert a.output.resolve().is_relative_to(HERE.resolve()) and not a.output.exists(), 'Fresh owned report output required'
    sources={}
    for doc,base in [(data,a.inputs.resolve().parent),(receipt,a.root_acceptance.resolve().parent)]:
        for ref in refs(doc):
            source=Path(ref['path']);source=source if source.is_absolute() else base/source
            assert source.is_file() and source.stat().st_size==ref['bytes'] and sha(source)==ref['sha256'];sources[ref['sha256']]=source
    def source(ref):return sources[ref['sha256']]
    a.output.mkdir(parents=True);figures=a.output/'figures';figures.mkdir()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak
    from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.graphics.shapes import Drawing,Rect,String
    from PIL import Image as PILImage
    from pypdf import PdfReader
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','savefig.facecolor':'white'})
    cells=data['cells'];seeds=data['protocol']['expected_seeds'];names={'raster':'Rasterization','pt':'Path tracing'}
    matrix=figures/'four-combinations.png';fig,axs=plt.subplots(2,2,figsize=(6.0,3.2),sharex=True,layout='constrained')
    for row,train in enumerate(['raster','pt']):
        for col,target in enumerate(['raster','pt']):
            ax=axs[row,col];v=np.asarray([next(c['core_IoU'] for c in cells if c['seed']==s and c['training_domain']==train and c['evaluation_domain']==target) for s in seeds])*100
            ax.set_facecolor(plt.cm.Blues(.04+.35*float(v.mean()/100)));ax.hlines(.35,float(v.min()),float(v.max()),color='#136e83',linewidth=3);ax.scatter(v,np.full(len(v),.35)+np.linspace(-.055,.055,len(v)),color='#102b44',s=24,zorder=3)
            ax.text(.5,.75,f'{v.mean():.1f}%',ha='center',va='center',fontsize=24,fontweight='bold',transform=ax.transAxes,color='#102b44');ax.set_ylim(0,1);ax.set_xlim(0,100);ax.set_yticks([]);ax.set_xticks([0,50,100]);ax.tick_params(axis='x',labelsize=8)
            if row==0:ax.set_title('Test: '+names[target],fontweight='bold')
            if col==0:ax.set_ylabel('Train: '+names[train],fontsize=10)
    fig.savefig(matrix,dpi=220);plt.close(fig)
    components=figures/'component-recognition.png';fig,ax=plt.subplots(figsize=(7.0,2.55),layout='constrained');friendly=['Main mirror','Support structure','Sunshield','Spacecraft bus','Solar array','Antenna','Sensors','Insulation'];y=np.arange(8)
    for offset,train,color in [(-.17,'raster','#648596'),(.17,'pt','#147d92')]:
        values=[];lo=[];hi=[]
        for cid in range(1,9):
            v=[next(m['IoU'] for m in c['class_metrics'] if m['class_id']==cid) for c in cells if c['training_domain']==train and c['evaluation_domain']=='pt'];v=[100*x for x in v if x is not None]
            values.append(float(np.mean(v)) if v else np.nan);lo.append(float(np.min(v)) if v else np.nan);hi.append(float(np.max(v)) if v else np.nan)
        values=np.asarray(values);lo=np.asarray(lo);hi=np.asarray(hi);ax.barh(y+offset,values,.30,color=color,label=names[train]+' training');ok=np.isfinite(values);ax.errorbar(values[ok],(y+offset)[ok],xerr=np.vstack([values[ok]-lo[ok],hi[ok]-values[ok]]),fmt='none',ecolor='#102b44',capsize=2,linewidth=1)
    ax.set_yticks(y,friendly);ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xlabel('Component IoU on path-traced test images (%)');ax.legend(fontsize=8,loc='lower right');fig.savefig(components,dpi=220);plt.close(fig)
    styles=getSampleStyleSheet()
    for name,size,leading,color in [('TitleP',23,27,'#102b44'),('HeadP',15,19,'#102b44'),('BodyP',10.5,14.5,'#182a39'),('SmallP',8,11,'#506474')]:
        styles.add(ParagraphStyle(name=name,fontName='Helvetica-Bold' if name in ['TitleP','HeadP'] else 'Helvetica',fontSize=size,leading=leading,textColor=colors.HexColor(color),spaceAfter=9))
    def para(text,style='BodyP'):
        display=str(text)
        for before,after in [('\u2010','-'),('\u2011','-'),('\u2012','-'),('\u2013','-'),('\u2014','-'),('\u2212','-'),('\u2018',"'"),('\u2019',"'"),('\u201c','"'),('\u201d','"'),('\u2264','<='),('\u2265','>=')]:display=display.replace(before,after)
        return Paragraph(html.escape(display).replace('\n','<br/>'),styles[style])
    def image(ref,width,maxheight=None):
        file=source(ref) if isinstance(ref,dict) else Path(ref)
        with PILImage.open(file) as im:w,h=im.size
        scale=min(width/w,maxheight/h if maxheight else width/w);return Image(str(file),width=w*scale,height=h*scale)
    def table(rows,widths):
        t=Table([[para(v,'SmallP') for v in row] for row in rows],colWidths=widths,hAlign='LEFT');t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e7eef3')),('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,-1),.35,colors.HexColor('#cbd6df')),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]));return t
    def color_legend(example):
        palette=json.loads(source(example['reference']['class_map']).read_bytes())
        labels=['Background','Main mirror','Structure','Sunshield','Bus','Solar array','Antenna','Sensors','Insulation','Inspector']
        assert len(palette['palette_RGB'])==len(labels)==10
        drawing=Drawing(515,32)
        for i,(rgb,label) in enumerate(zip(palette['palette_RGB'],labels)):
            x=(i%5)*103;y=21-(i//5)*15
            drawing.add(Rect(x,y,9,9,fillColor=colors.Color(*(v/255 for v in rgb)),strokeColor=colors.HexColor('#80909b'),strokeWidth=.3))
            drawing.add(String(x+13,y+1,label,fontName='Helvetica',fontSize=7.5,fillColor=colors.HexColor('#182a39')))
        return drawing
    story=[];add=lambda *x:story.extend(x);flight=data['original_flight'];example=next(x for x in data['examples'] if x['view_id']==85 and x['purpose']=='fixed');seed=50 if 50 in seeds else seeds[0]
    add(para('Inspecting a simulated space telescope','TitleP'),para('SIMULATED inspection flight','HeadP'),para('A learned PPO policy chose where to look next. A separate motion controller moved the simulated craft around the full JWST model, captured images and brought it home.'))
    add(table([['Captured images','Simulated duration','Contacts'],[str(flight['capture_count']),f"{flight['mission_time_s']/60:.1f} minutes",str(flight['contacts'])]],[171,172,172]),Spacer(1,9),image(flight['image'],515,285),para(flight['image_caption'],'SmallP'))
    add(para(f"The flight met its defined inspection targets and returned within {flight['home_error_m']:.2f} m of its start. Its {flight['path_length_m']:.1f} m route covered only part of the model's surfaces. Geometric visibility and the image-detail proxy are different measures; the proxy has not been validated as readable inspection or defect detection."))
    add(para('The saved flight used its original image model. The new recognition models below were tested separately and did not fly that route. Improved recognition has not been shown to improve navigation here.'))
    add(para('The technical appendix gives the policy ancestry, motion-control contribution, precise coverage definitions and source evidence.','SmallP'),PageBreak())
    add(para('One spacecraft view, two ways to make an image','TitleP'),para('Rasterization projects scene geometry onto an image; path tracing follows simulated light paths. Both use the same camera position and spacecraft geometry. CAD component IDs supply reference labels for training and evaluating recognition.'))
    add(Table([[image(example['raster_RGB'],167),image(example['pt_RGB'],167),image(example['reference']['display_png'],167)]],colWidths=[172,172,171]),table([['Rasterization','Path tracing','CAD reference labels']],[172,172,171]),color_legend(example),para('This fixed, preselected view is largely in shadow. Authored labels identify geometry that may not be visually recognizable in the images.','SmallP'),Spacer(1,5))
    add(para('A controlled test of recognition','HeadP'),para('We trained matching image-recognition models from scratch on each rendering method, then tested each model on images from both. The four combinations separate training-image style from test-image style.'))
    add(para('We changed the stability test after seeing failed development renders. The accepted test checks the decoded RGB images and resized inputs that the models actually use, while retaining an aggregate HDR guardrail. Some small or shadowed components still had unstable radiance estimates. Passing the revised test does not make those radiance estimates converged or physically correct.'))
    add(para(f"The study uses {data['protocol']['TRAIN_views_per_domain']} training views, {data['protocol']['DEV_views_per_domain']} development views and {len(data['protocol']['FINAL_view_ids'])} held-out test views for each image style. Both arms use the same labels and views. Each run evaluated 30 epochs (1,950 updates); its own development images selected a checkpoint, so selected weight ages can differ."))
    add(para('This is a controlled synthetic scene with shared material and lighting approximations. It does not validate either renderer against a real camera or demonstrate native-material fidelity. Detailed original failures and the revised protocol remain in the appendix.','SmallP'),PageBreak())
    add(para('What transfers between image styles?','TitleP'),para('IoU measures overlap between predicted and labelled component regions; higher is better. The main score averages the mirror, sunshield and spacecraft bus. Each dot is one matched training run.'))
    variability=f'All {len(seeds)} expected runs are included. The mean and full range describe these runs, not a confidence interval.' if len(seeds)>1 else 'One matched run was completed under the predeclared clock rule; between-run variability cannot be estimated.'
    add(image(matrix,420,285),para(variability,'SmallP'))
    delta=data['primary_mean_difference_pp']
    mean_core=lambda train,target:100*float(np.mean([c['core_IoU'] for c in cells if c['training_domain']==train and c['evaluation_domain']==target]))
    raster_r,raster_pt,pt_pt=mean_core('raster','raster'),mean_core('raster','pt'),mean_core('pt','pt')
    add(para(f"On path-traced test images, path-tracing training raised mean core overlap from {raster_pt:.2f}% to {pt_pt:.2f}% ({delta:+.2f} percentage points). Rasterization training scored {raster_r:.2f}% on rasterized images, falling to {raster_pt:.2f}% on path-traced images ({raster_r-raster_pt:.2f} points lower)."))
    add(image(components,490,215))
    bus=[100*next(m['IoU'] for m in c['class_metrics'] if m['class_id']==4) for c in cells if c['training_domain']==c['evaluation_domain']=='pt']
    add(para('Recognition remains weak: path-tracing-trained bus IoU averages '+f'{np.mean(bus):.2f}%'+'. Antenna and sensor IoU are zero in both runs. Seed51 sunshield recognition regressed, and rasterized test results are mixed. This is not a universal improvement or inspection readiness.','SmallP'))
    chosen=[]
    for train in ['raster','pt']:
        pred=next(x for x in example['predictions'] if x['seed']==seed and x['training_domain']==train and x['evaluation_domain']=='pt');chosen.append(pred['prediction']['display_png'])
    add(Table([[image(example['reference']['display_png'],165,88),image(chosen[0],165,88),image(chosen[1],165,88)]],colWidths=[172,172,171]),color_legend(example),para('Fixed shadowed view: reference labels, rasterization-trained prediction, path-tracing-trained prediction. Labels need not be visually recognizable. The viewer retains all predictions and missed regions.','SmallP'),PageBreak())
    add(para('What this study establishes - and what it does not','TitleP'),para('Each model was trained for the same 30 rounds through its training images. Separate development images chose which saved version to keep. The two paired runs show variation in this study; they are too few to quantify uncertainty or establish real-camera performance.'))
    add(para('The test images are farther away and aim differently from the training images, so they do not represent near-range flight testing. CAD labels do not prove that a feature is visible or readable. All test views, dark images and poorly recognized components remain in the evidence.'))
    add(para('Time and computation','HeadP'))
    time=data['timing'];timing_rows=[['Measured stage','Recorded time'],['Training-image generation',f"{time['input_generation_wall_s']/60:.1f} min"],['All matched model fits',f"{time['total_fit_wall_s']/60:.1f} min"],['Held-out generation and scoring',f"{(time['FINAL_generation_wall_s']+time['total_scoring_wall_s'])/60:.1f} min"]]
    add(table(timing_rows,[310,205]),para('These are sums of recorded stage times, not total campaign duration. Detailed renderer timers, hardware, overlap and measurement limits remain in the appendix; this is not a renderer speedup comparison.','SmallP'))
    cost=data.get('cost')
    if cost:
        settled=cost.get('settled_spend_USD');add(para(f"Settled cost: USD {settled:.2f}." if settled is not None else 'Provider cost reconciliation is pending; a spending commitment is not treated as settled expenditure.','SmallP'))
    else:add(para('The evidence index retains the provider cost/commitment ledger. A commitment ceiling is not settled expenditure.','SmallP'))
    add(para('Flight and recognition are separate evidence','HeadP'))
    if data['replay']['status']=='not_performed':add(para('No new-model flight or fixed-trajectory replay was performed for this recognition comparison. The original same-state feedback check changed 105 inputs but changed 0 of 127 selected actions.'))
    else:
        pairs=[r for r in data['replay']['pairwise_results'] if r['comparison']=='same_model_two_render_inputs']
        assert {(r['seed'],r['training_domain']) for r in pairs}=={(s,d) for s in seeds for d in ['raster','pt']}
        add(para('Changing the render input while holding the recognition model, actor and all 63 saved flight poses fixed changed proposed actions:'))
        add(table([['Seed','Recognition training','Unflown proposed-action differences']]+[[r['seed'],names[r['training_domain']],f"{r['changed_argmax_actions']} / {r['decisions']}"] for r in sorted(pairs,key=lambda r:(r['seed'],['raster','pt'].index(r['training_domain'])))],[52,173,290]))
        add(para('All four comparisons are shown. Original image/depth quality and physical states stayed fixed. These proposals were never executed; decision sensitivity does not establish better navigation or a route gain.','SmallP'))
    add(para('The result is limited to this controlled simulation, its revised RGB-stability test and its test-view shift. It does not demonstrate real-camera generalization, defect detection, production readiness or a new navigation advantage.'))
    add(para('Next steps and open questions','HeadP'),para('Can bus, antenna and sensor recognition become reliable? Do the changed decisions improve complete closed-loop flights using the new models? Do recognition and image quality transfer to real cameras?'))
    add(para('Accompanying material: interactive evidence viewer, technical appendix, all runs and component results, retained failures, exact sources and reproduction instructions. Browser playback remains unverified under the existing local-file restriction.','SmallP'))
    pdf=a.output/'JWST-simulated-inspection-and-recognition.pdf'
    def footer(c,doc):
        c.setStrokeColor(colors.HexColor('#cbd6df'));c.line(40,34,555,34);c.setFont('Helvetica',8);c.setFillColor(colors.HexColor('#506474'));c.drawString(40,22,'Controlled synthetic study | Simulated flight | Technical appendix accompanies this briefing');c.drawRightString(555,22,str(doc.page))
    SimpleDocTemplate(str(pdf),pagesize=A4,leftMargin=40,rightMargin=40,topMargin=36,bottomMargin=48).build(story,onFirstPage=footer,onLaterPages=footer)
    pages=len(PdfReader(pdf).pages);assert pages==4, f'Expected4publicpages, got{pages}; inspect and adjust layout before delivery'
    text='\n'.join(x.extract_text() for x in PdfReader(pdf).pages);assert 'SIMULATED inspection flight' in text and 'IoU measures overlap' in text
    manifest={'inputs_sha256':sha(a.inputs),'root_acceptance_sha256':sha(a.root_acceptance),'PDF':{'path':pdf.name,'sha256':sha(pdf),'bytes':pdf.stat().st_size},'pages':pages,'actual_inputs_validated':True,'source_hashes_verified':len(sources),'visual_review_pending':True,'browser_rehearsal':False,'new_inference_or_scoring':False,'PDF_operation_marker_not_repeated':True}
    (a.output/'BUILD-CHECK.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8');print(json.dumps(manifest))

if __name__=='__main__':main()
