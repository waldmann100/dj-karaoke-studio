on run
	set hier to POSIX path of (path to me)
	set ordner to do shell script "dirname " & quoted form of (do shell script "echo " & quoted form of hier & " | sed 's:/*$::'")
	-- Sicherheit: nur den eigenen Ordner anfassen
	try
		do shell script "test -f " & quoted form of (ordner & "/Programm/karaoke_studio.py")
	on error
		display alert "Hier ist kein DJ Karaoke Studio installiert."
		return
	end try
	set antwort to button returned of (display dialog "DJ Karaoke Studio entfernen?" & return & return & "„Songs behalten“ löscht Programm und KI-Modelle, deine Songs und Texte bleiben im Ordner." & return & return & "„Alles löschen“ entfernt auch alle Songs und Texte endgültig." buttons {"Alles löschen", "Songs behalten", "Abbrechen"} default button "Songs behalten" cancel button "Abbrechen" with icon caution)
	if antwort is "Alles löschen" then
		display dialog "Wirklich auch alle Songs und Texte löschen? Das lässt sich nicht rückgängig machen." buttons {"Abbrechen", "Endgültig löschen"} default button "Abbrechen" cancel button "Abbrechen" with icon stop
	end if
	do shell script "curl -s -m 3 -X POST -d '{}' http://127.0.0.1:8766/quit >/dev/null 2>&1; sleep 2; true"
	set q to quoted form of ordner
	do shell script "cd " & q & " && rm -rf Programm Modelle 'DJ Karaoke Studio.app' 'DJ Karaoke Studio deinstallieren.app'"
	if antwort is "Alles löschen" then do shell script "rm -rf " & q & "/Songs; rm -f " & q & "/.DS_Store; rmdir " & q & " 2>/dev/null; true"
	do shell script "pkgutil --volume \"$HOME\" --forget local.dj-karaoke.studio >/dev/null 2>&1; true"
	if antwort is "Alles löschen" then
		display dialog "DJ Karaoke Studio wurde vollständig entfernt." buttons {"OK"} default button "OK"
	else
		display dialog "DJ Karaoke Studio wurde entfernt. Deine Songs liegen weiter in:" & return & ordner & "/Songs" buttons {"OK"} default button "OK"
	end if
end run
