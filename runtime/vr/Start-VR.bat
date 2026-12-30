@echo off
rem Mario Kart World en VR (mkw-recomp + port Wiicompiled VR PLUS)
rem Avant : lance Virtual Desktop (ou SteamVR) et connecte le casque.
cd /d "%~dp0"


if not exist "%~dp0openxr_loader.dll" (
  echo openxr_loader.dll manquant a cote de mkw.exe
  pause
  exit /b 1
)

set MKW_VR=1
set MKW_VR_MODE=stereo
rem Le casque recoit l'image SDR, sans generation d'images
set MKW_HDR=off
set MKW_FRAMEGEN=off
rem Pas d'upscaler temporel : les deux yeux passent par le meme historique, il les melangerait
set MKW_TEMPORAL=off
rem Rendu stereo natif : les deux yeux a chaque image (le GPU dessine deux fois)
rem Scene 3D en 1800 lignes par oeil (3200x1800) ; 2160 plus net mais ~45-50 fps en course, 1440 si le PC rame
rem (MKW_VR_NATIVE_STEREO=0 : un oeil par image, deux fois moins de travail mais double vision a grande vitesse)
rem Volume du jeu (0..100)
if not defined MKW_VOLUME set MKW_VOLUME=10
rem la resolution de rendu se regle dans le menu (F1 > VR), enregistree dans mkw.ini
rem Premiere personne en course (clic du stick droit : camera du jeu) ; MKW_VR_CAMERA=game pour demarrer en camera du jeu
rem Volant : serrer les grips pres du volant du jeu ; MKW_VR_HANDLEBARS=1 pour une moto (guidon)
rem Corps : les bras du perso suivent les manettes ; MKW_VR_BODY=0 les laisse au jeu, MKW_VR_BODY_HAND=0.65 taille des mains
rem Volant : MKW_VR_WHEEL_SNAP=0.8 mains collees a la jante (0 = 1:1), MKW_VR_WHEEL_TILT=35 inclinaison du volant dessine
rem Le volant du kart tourne avec les mains (MKW_VR_WHEEL_TURN=0 : fixe)
rem Vibrations : MKW_VR_RUMBLE=100 (%% du jeu, 0 = aucune), MKW_VR_GRAB_PULSE=60 (prise du volant)
rem MKW_VR_FP_BACK=0.25 recul max des yeux derriere la tete ; MKW_VR_BODY_TORSO=auto|show|hide ; MKW_VR_FP_ROLL=0 pas de roulis sur rails/murs
rem MKW_VR_FP_FOLLOW=0 : le siege ne suit plus le kart dessine (rebond, derapage), seulement le roulis

start "" "%~dp0mkw.exe" --play
